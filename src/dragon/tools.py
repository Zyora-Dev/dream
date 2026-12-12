"""Turning ordinary Python functions into things a model can call.

A dev writes a normal function with type hints and a docstring. We introspect
it, build a Pydantic model from the signature, and emit JSON Schema. The model
sees the schema; the dev never writes one.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import ConfigDict, Field, ValidationError, create_model


class ToolError(Exception):
    """Raised inside a tool to send a message back to the model.

    The loop catches this and feeds the text back as a tool result, so the
    model can try something else. Use it for expected failures ("no such
    user"), not for bugs.
    """


@dataclass
class Tool:
    """A registered callable, plus the schema the model is shown."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    is_async: bool
    _validator: Any

    async def run(self, arguments: dict[str, Any]) -> Any:
        """Validate arguments, then call the function.

        A ValidationError here becomes a ToolError, because bad arguments are
        the model's mistake and the model is who needs to hear about it.
        """
        try:
            validated = self._validator(**arguments)
        except ValidationError as e:
            raise ToolError(f"Invalid arguments for '{self.name}': {e}") from e

        kwargs = {k: getattr(validated, k) for k in type(validated).model_fields}

        if self.is_async:
            return await self.fn(**kwargs)
        return await asyncio.to_thread(self.fn, **kwargs)


def _schema_from_signature(fn: Callable[..., Any], name: str) -> tuple[Any, dict[str, Any]]:
    """Build a Pydantic model from a function signature and return its schema."""
    signature = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    fields: dict[str, Any] = {}
    for param_name, param in signature.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue

        annotation = hints.get(param_name, Any)
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, Field(...))
        else:
            fields[param_name] = (annotation, Field(default=param.default))

    model = create_model(
        f"{name}_Arguments",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    schema = model.model_json_schema()
    schema.pop("title", None)
    return model, schema


class Registry:
    """A collection of tools, looked up by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """The tool list as the model should see it."""
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None,
         description: str | None = None) -> Any:
    """Mark a function as callable by an agent.

        @tool
        def get_weather(city: str) -> str:
            '''Look up the current weather for a city.'''
            ...

    The docstring becomes the description the model reads, so write it for
    the model, not for a human reader.
    """

    def wrap(f: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or f.__name__
        tool_description = description or inspect.getdoc(f) or ""
        validator, schema = _schema_from_signature(f, tool_name)

        f.__dragon_tool__ = Tool(  # type: ignore[attr-defined]
            name=tool_name,
            description=tool_description,
            parameters=schema,
            fn=f,
            is_async=inspect.iscoroutinefunction(f),
            _validator=validator,
        )
        return f

    if fn is None:
        return wrap
    return wrap(fn)


def collect(fns: list[Callable[..., Any]]) -> Registry:
    """Build a Registry from decorated functions."""
    registry = Registry()
    for f in fns:
        t = getattr(f, "__dragon_tool__", None)
        if t is None:
            raise ValueError(f"{f.__name__} is not decorated with @tool")
        registry.add(t)
    return registry
