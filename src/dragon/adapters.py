"""Talking to models.

One interface, many providers. The loop never knows which provider it is
using -- it asks for a reply and gets a Message back.

Most providers speak OpenAI's wire format, so OpenAICompatible covers
Fireworks, Sarvam, Groq, Together, Ollama, vLLM and OpenAI itself. Providers
with their own shape (Anthropic) get their own subclass.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .events import ReasoningDelta, TextDelta, ToolCallDelta, Usage
from .messages import Message, ToolCall
from .structured import OutputSpec


class ModelError(Exception):
    """The provider could not be reached, or refused the request.

    Unlike a tool failure -- which is handed back to the model as text -- a
    ModelError means the model itself is unavailable, so there is nobody to
    hand it to. The loop lets it propagate.
    """


class Retryable(ModelError):
    """A transient failure: rate limit, timeout, 5xx. Worth trying again."""


class ModelAdapter(Protocol):
    """What the loop needs from a provider."""

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        output: OutputSpec | None = None,
    ) -> Message: ...

    async def aclose(self) -> None: ...


def _parse_arguments(raw: Any, tool_name: str) -> dict[str, Any]:
    """Tool arguments arrive as a JSON *string* and may be malformed.

    The model generated this text; nothing guarantees it is valid. We raise
    ValueError here and let the loop turn it into a message the model can
    correct, rather than killing the run.
    """
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Tool call '{tool_name}' had arguments that are not valid JSON: {e}"
        ) from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Tool call '{tool_name}' arguments must be a JSON object, got {type(parsed).__name__}"
        )
    return parsed



class _ToolCallAccumulator:
    """Reassembles tool calls that arrive in fragments.

    A streaming provider sends a tool call across many chunks:

        {"index": 0, "id": "c1", "function": {"name": "get_w", "arguments": ""}}
        {"index": 0, "function": {"arguments": "{\"ci"}}
        {"index": 0, "function": {"arguments": "ty\": \"Chennai\"}"}}

    Only the concatenation is valid JSON, and `index` is what correlates the
    pieces -- not `id`, which usually appears once. Parsing early produces
    garbage, so nothing is parsed until finish().
    """

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, str]] = {}

    def add(self, raw: dict[str, Any]) -> ToolCallDelta:
        index = raw.get("index", 0)
        entry = self._calls.setdefault(index, {"id": "", "name": "", "arguments": ""})

        if raw.get("id"):
            entry["id"] = raw["id"]
        function = raw.get("function") or {}
        if function.get("name"):
            # Some providers resend the name on every fragment; others send
            # it once. Overwrite rather than append, or names double up.
            entry["name"] = function["name"]
        fragment = function.get("arguments") or ""
        if fragment:
            entry["arguments"] += fragment

        return ToolCallDelta(
            step=0,
            index=index,
            name=entry["name"],
            arguments_fragment=fragment,
        )

    def finish(self) -> tuple[ToolCall, ...]:
        """Parse the accumulated fragments into tool calls."""
        out: list[ToolCall] = []
        for index in sorted(self._calls):
            entry = self._calls[index]
            if not entry["name"]:
                continue
            out.append(
                ToolCall(
                    id=entry["id"] or f"call_{index}",
                    name=entry["name"],
                    arguments=_parse_arguments(entry["arguments"], entry["name"]),
                )
            )
        return tuple(out)

    def __bool__(self) -> bool:
        return bool(self._calls)


@dataclass
class OpenAICompatible:
    """Any provider speaking POST /chat/completions.

    Verified against Fireworks (base https://api.fireworks.ai/inference/v1)
    and Sarvam V2 (base https://api.sarvam.ai/v2). Also fits Groq, Together,
    Ollama, vLLM and OpenAI.

    `auth_header` exists because Sarvam's native header is
    `api-subscription-key`, not `Authorization`.
    """

    model: str
    base_url: str
    api_key: str = ""
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    max_tokens: int = 4096
    temperature: float | None = None
    timeout: float = 120.0
    native_structured_output: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    _client: httpx.AsyncClient | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers[self.auth_header] = f"{self.auth_prefix}{self.api_key}"
            self._client = httpx.AsyncClient(timeout=self.timeout, headers=headers)
        return self._client

    def _encode(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                # Each result is its own message, keyed to the call it answers.
                for r in m.tool_results:
                    out.append(
                        {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                    )
            elif m.role == "assistant" and m.tool_calls:
                out.append(
                    {
                        "role": "assistant",
                        "content": m.content or None,
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": json.dumps(c.arguments),
                                },
                            }
                            for c in m.tool_calls
                        ],
                    }
                )
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _body(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        stream: bool = False,
        output: OutputSpec | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._encode(messages),
            # Sarvam V2 does not default max_tokens for most models, so we
            # always send it.
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            body["tool_choice"] = "auto"
        if stream:
            body["stream"] = True
        if output is not None and self.native_structured_output:
            body["response_format"] = output.response_format()
        body.update(self.extra_body)
        return body

    def _check(self, status: int, text: str) -> None:
        """Map an HTTP status to the right exception.

        Sarvam returns 403 for bad auth where others return 401; neither is
        worth retrying.
        """
        if status == 429 or status >= 500:
            raise Retryable(f"{self.model} returned {status}: {text[:300]}")
        if status >= 400:
            raise ModelError(f"{self.model} returned {status}: {text[:300]}")

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        output: OutputSpec | None = None,
    ) -> Message:
        body = self._body(messages, tools, output=output)

        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions", json=body
            )
        except httpx.TimeoutException as e:
            raise Retryable(f"Request to {self.model} timed out") from e
        except httpx.HTTPError as e:
            raise ModelError(f"Could not reach {self.base_url}: {e}") from e

        self._check(response.status_code, response.text)
        return self._decode(response.json())

    @staticmethod
    def _usage(payload: dict[str, Any]) -> Usage | None:
        """Token counts, where the provider reports them.

        Providers differ on whether reasoning tokens are counted separately
        or folded into completion_tokens; we record what arrives rather than
        trying to reconcile it.
        """
        raw = payload.get("usage")
        if not raw:
            return None
        return Usage(
            step=0,
            prompt_tokens=raw.get("prompt_tokens", 0),
            completion_tokens=raw.get("completion_tokens", 0),
            total_tokens=raw.get("total_tokens", 0),
        )

    def _decode(self, payload: dict[str, Any]) -> Message:
        choices = payload.get("choices") or []
        if not choices:
            raise ModelError(f"No choices in response from {self.model}")
        message = choices[0].get("message") or {}

        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function") or {}
            name = fn.get("name") or ""
            calls.append(
                ToolCall(
                    id=raw.get("id") or f"call_{len(calls)}",
                    name=name,
                    arguments=_parse_arguments(fn.get("arguments"), name),
                )
            )

        # Models often pad content with leading newlines, especially when
        # reasoning is enabled. Strip it so it does not surface downstream.
        return Message(
            role="assistant",
            content=(message.get("content") or "").strip(),
            tool_calls=tuple(calls),
            usage=self._usage(payload),
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        output: OutputSpec | None = None,
    ) -> AsyncIterator[Any]:
        """Yield fragments as they arrive, then the assembled Message last.

        Everything before the final item is an event (TextDelta,
        ReasoningDelta, ToolCallDelta, Usage). The last item is the complete
        Message, so the loop can continue exactly as it does unstreamed.
        """
        body = self._body(messages, tools, stream=True, output=output)
        text_parts: list[str] = []
        accumulator = _ToolCallAccumulator()
        usage: Usage | None = None

        try:
            async with self.client.stream(
                "POST", f"{self.base_url}/chat/completions", json=body
            ) as response:
                if response.status_code >= 400:
                    # The body has not been read yet on an error response.
                    await response.aread()
                    self._check(response.status_code, response.text)

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        # A truncated or keep-alive line. Skip it rather than
                        # failing a response that is otherwise fine.
                        continue

                    if chunk.get("usage"):
                        u = chunk["usage"]
                        usage = Usage(
                            step=0,
                            prompt_tokens=u.get("prompt_tokens", 0),
                            completion_tokens=u.get("completion_tokens", 0),
                            total_tokens=u.get("total_tokens", 0),
                        )
                        yield usage

                    # The final usage chunk has an empty choices array, so
                    # this must come after the usage check, not before.
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    if delta.get("reasoning_content"):
                        yield ReasoningDelta(step=0, text=delta["reasoning_content"])
                    if delta.get("content"):
                        text_parts.append(delta["content"])
                        yield TextDelta(step=0, text=delta["content"])
                    for raw in delta.get("tool_calls") or []:
                        yield accumulator.add(raw)

        except httpx.TimeoutException as e:
            raise Retryable(f"Stream from {self.model} timed out") from e
        except httpx.HTTPError as e:
            raise ModelError(f"Could not reach {self.base_url}: {e}") from e

        yield Message(
            role="assistant",
            content="".join(text_parts).strip(),
            tool_calls=accumulator.finish(),
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def fireworks(model: str, api_key: str | None = None, **kwargs: Any) -> OpenAICompatible:
    """Fireworks. Model ids look like 'accounts/fireworks/models/<name>'."""
    return OpenAICompatible(
        model=model,
        base_url="https://api.fireworks.ai/inference/v1",
        api_key=api_key or os.environ.get("FIREWORKS_API_KEY", ""),
        **kwargs,
    )


def sarvam(model: str, api_key: str | None = None, **kwargs: Any) -> OpenAICompatible:
    """Sarvam V2. Model ids are case-sensitive, e.g. 'sarvam-105b'."""
    return OpenAICompatible(
        model=model,
        base_url="https://api.sarvam.ai/v2",
        api_key=api_key or os.environ.get("SARVAM_API_KEY", ""),
        auth_header="api-subscription-key",
        auth_prefix="",
        **kwargs,
    )
