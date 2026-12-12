"""Typed results instead of string parsing.

    class Invoice(BaseModel):
        number: str
        total: float

    run = await agent.run("Extract the invoice", output=Invoice)
    run.value.total        # a float, not a string you parsed

Where the provider supports it, the schema constrains decoding server-side
so malformed JSON is impossible. Where it does not, dragon asks for JSON in
the prompt and validates the reply, feeding failures back to the model to
correct -- the same recovery rule the rest of the loop follows.

What this does not do
---------------------
A schema constrains *shape*, never *truth*. A validated Invoice can be
entirely fabricated: right types, right fields, invented values. In testing,
sarvam-105b with reasoning disabled returned a well-formed invoice for
"Acme Corp" from an email that mentioned no such vendor, and the line items
summed correctly to the invented total -- so an internal-consistency check
passed on fiction.

If the values must be real, check them against the source yourself. That is
an application concern and dragon cannot do it for you.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OutputError(Exception):
    """The model's reply could not be turned into the requested type.

    Raised only after the model has been given its retries. The message
    names the field that failed, because "validation error" alone sends a
    developer hunting through a 200-line schema.
    """


@dataclass
class OutputSpec:
    """A requested output type, and how to ask a provider for it."""

    model: Type[BaseModel]
    strict: bool = True

    @property
    def name(self) -> str:
        # Providers restrict this to alphanumerics, underscores and dashes.
        return re.sub(r"[^A-Za-z0-9_-]", "_", self.model.__name__)

    def json_schema(self) -> dict[str, Any]:
        schema = self.model.model_json_schema()
        return _tighten(schema)

    def response_format(self) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.name,
                "strict": self.strict,
                "schema": self.json_schema(),
            },
        }

    def instruction(self) -> str:
        """The prompt-based fallback, for providers without native support."""
        return (
            "Reply with a single JSON object and nothing else -- no prose, no "
            "markdown fences. It must match this schema exactly:\n\n"
            f"{json.dumps(self.json_schema(), indent=2)}"
        )

    def parse(self, text: str) -> BaseModel:
        """Turn a reply into the requested type, or explain why it failed."""
        raw = _extract_json(text)
        if raw is None:
            raise OutputError(
                f"Expected a JSON object matching {self.model.__name__}, but the "
                f"reply contained no JSON.\n\n  reply: {text[:200]!r}\n\n"
                "  If this model streams its thinking, the JSON may be in the "
                "reasoning trace instead of the content. Set "
                "reasoning_effort='none' on the adapter."
            )
        try:
            return self.model.model_validate(raw)
        except ValidationError as e:
            raise OutputError(
                f"The reply was JSON but did not match {self.model.__name__}:\n\n"
                f"{_explain(e)}\n\n  received: {json.dumps(raw)[:300]}"
            ) from e

    def repair_prompt(self, error: str) -> str:
        """What to send the model so it can fix its own output."""
        return (
            f"Your reply could not be parsed:\n\n{error}\n\n"
            "Reply again with only the corrected JSON object."
        )


def _tighten(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a Pydantic schema acceptable to strict providers.

    Strict mode generally requires additionalProperties: false on every
    object and every property listed as required. Pydantic emits neither by
    default, so a schema that works unstrict silently fails strict.
    """
    schema = dict(schema)

    if schema.get("type") == "object" or "properties" in schema:
        schema.setdefault("additionalProperties", False)
        properties = schema.get("properties") or {}
        if properties:
            schema["required"] = list(properties)
        schema["properties"] = {k: _tighten(v) for k, v in properties.items()}

    if "items" in schema and isinstance(schema["items"], dict):
        schema["items"] = _tighten(schema["items"])

    for key in ("$defs", "definitions"):
        if key in schema:
            schema[key] = {k: _tighten(v) for k, v in schema[key].items()}

    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            schema[key] = [_tighten(v) for v in schema[key]]

    return schema


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> Any:
    """Find the JSON in a reply that may be wrapped in prose or fences."""
    if not text:
        return None

    candidates: list[str] = [text.strip()]

    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    # A bare object or array embedded in prose.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, (dict, list)):
            return parsed
    return None


def _explain(error: ValidationError) -> str:
    """Render a validation error as something a person can act on."""
    lines = []
    for item in error.errors():
        location = ".".join(str(p) for p in item["loc"]) or "(root)"
        lines.append(f"  - {location}: {item['msg']}")
    return "\n".join(lines)
