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


class Truncated(ModelError):
    """The model ran out of tokens before it finished.

    Not retryable as-is: the same request will truncate again. The message
    says what to change.
    """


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
    extra_query: dict[str, str] = field(default_factory=dict)
    """Query parameters every request carries. Azure needs api-version."""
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
                f"{self.base_url}/chat/completions", json=body,
                params=self.extra_query or None,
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

        choice = choices[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason")

        # A reply cut off at the token limit is not an answer. Reasoning
        # tokens count against max_tokens, so a thinking model can spend
        # the whole budget and return content="" with finish_reason
        # "length" -- live, sarvam-105b did exactly that reviewing a 10KB
        # file, at 4,096 tokens and again at 16,000.
        if finish == "length" and not (message.get("content") or "").strip():
            reasoning = len(message.get("reasoning_content") or "")
            suggested = max(self.max_tokens * 2, 8_000)
            raise Truncated(
                f"{self.model} hit its token limit before writing a reply "
                f"(max_tokens={self.max_tokens}"
                + (f", and spent the whole budget on {reasoning:,} characters "
                   "of reasoning" if reasoning else "")
                + ").\n\n"
                "  Turn reasoning off for this call:\n"
                "    extra_body={'reasoning_effort': 'none'}\n"
                f"  Or give it room:  max_tokens={suggested:,}\n\n"
                "  Reasoning tokens are billed and counted like any other "
                "output. Measured on sarvam-105b, 'low' produced *more* "
                "reasoning than the default -- only 'none' stops it, and a "
                "larger budget can simply be spent thinking: the same "
                "request truncated at 4,096, 16,000 and 32,000 tokens."
            )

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
        finish_reason: str | None = None

        try:
            async with self.client.stream(
                "POST", f"{self.base_url}/chat/completions", json=body,
                params=self.extra_query or None,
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
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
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

        content = "".join(text_parts).strip()
        calls = accumulator.finish()
        if finish_reason == "length" and not content and not calls:
            raise Truncated(
                f"{self.model} hit its token limit before writing a reply "
                f"(max_tokens={self.max_tokens}). Set "
                "extra_body={'reasoning_effort': 'none'}, or raise "
                "max_tokens."
            )

        yield Message(
            role="assistant",
            content=content,
            tool_calls=calls,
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


@dataclass
class Anthropic:
    """Claude, which does not speak the OpenAI shape.

    Four differences that matter:

    - The system prompt is a top-level `system` field, not a message.
    - Content is a list of typed blocks, so a tool call is a `tool_use`
      block inside the assistant's content rather than a parallel array.
    - A tool result is a `tool_result` block in a *user* message, and all
      results for one turn must be in a single message. Splitting them
      teaches the model to stop making parallel calls.
    - Arguments arrive already parsed; there is no JSON string to decode.

    Current models are listed at platform.claude.com; `claude-opus-5-5`
    is a reasonable default.
    """

    model: str = "claude-opus-5-5"
    base_url: str = "https://api.anthropic.com/v1"
    api_key: str = ""
    api_version: str = "2023-06-01"
    max_tokens: int = 16384
    temperature: float | None = None
    timeout: float = 600.0
    native_structured_output: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)
    _client: httpx.AsyncClient | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.api_key:
            self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={
                    "content-type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": self.api_version,
                },
            )
        return self._client

    def _encode(self, messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """Split dragon's messages into Anthropic's (system, messages)."""
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []

        for m in messages:
            if m.role == "system":
                system_parts.append(str(m.content))
                continue

            if m.role == "tool":
                # Every result for a turn goes in ONE user message.
                out.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": str(r.content),
                            **({"is_error": True} if not r.ok else {}),
                        }
                        for r in m.tool_results
                    ],
                })
                continue

            if m.role == "assistant" and m.tool_calls:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": str(m.content)})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": c.id,
                        "name": c.name,
                        "input": c.arguments,
                    }
                    for c in m.tool_calls
                )
                out.append({"role": "assistant", "content": blocks})
                continue

            # Anthropic rejects an empty content string.
            if m.content:
                out.append({"role": m.role, "content": str(m.content)})

        return "\n\n".join(system_parts), out

    def _body(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        stream: bool = False,
        output: OutputSpec | None = None,
    ) -> dict[str, Any]:
        system, encoded = self._encode(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": encoded,
        }
        if system:
            body["system"] = system
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]
        if stream:
            body["stream"] = True
        body.update(self.extra_body)
        return body

    def _check(self, status: int, text: str) -> None:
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
        if not self.api_key:
            raise ModelError(
                "ANTHROPIC_API_KEY is not set. Export it, or pass "
                "api_key= to the adapter."
            )
        try:
            response = await self.client.post(
                f"{self.base_url}/messages", json=self._body(messages, tools)
            )
        except httpx.TimeoutException as e:
            raise Retryable(f"Request to {self.model} timed out") from e
        except httpx.HTTPError as e:
            raise ModelError(f"Could not reach {self.base_url}: {e}") from e

        self._check(response.status_code, response.text)
        return self._decode(response.json())

    def _decode(self, payload: dict[str, Any]) -> Message:
        text_parts: list[str] = []
        calls: list[ToolCall] = []

        for block in payload.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                text_parts.append(block.get("text") or "")
            elif kind == "tool_use":
                calls.append(
                    ToolCall(
                        id=block.get("id") or f"call_{len(calls)}",
                        name=block.get("name") or "",
                        # Already an object; no JSON string to decode.
                        arguments=block.get("input") or {},
                    )
                )
            # thinking / redacted_thinking blocks are ignored: dragon does
            # not replay them, and the API drops ones it cannot read.

        usage = None
        raw = payload.get("usage")
        if raw:
            prompt = raw.get("input_tokens", 0)
            completion = raw.get("output_tokens", 0)
            usage = Usage(
                step=0,
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            )

        return Message(
            role="assistant",
            content="".join(text_parts).strip(),
            tool_calls=tuple(calls),
            usage=usage,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        output: OutputSpec | None = None,
    ) -> AsyncIterator[Any]:
        """Anthropic streams named SSE events, not bare data lines."""
        if not self.api_key:
            raise ModelError("ANTHROPIC_API_KEY is not set.")

        text_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        usage: Usage | None = None
        prompt_tokens = 0

        try:
            async with self.client.stream(
                "POST", f"{self.base_url}/messages",
                json=self._body(messages, tools, stream=True),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._check(response.status_code, response.text)

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue

                    kind = event.get("type")

                    if kind == "message_start":
                        raw = (event.get("message") or {}).get("usage") or {}
                        prompt_tokens = raw.get("input_tokens", 0)

                    elif kind == "content_block_start":
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            blocks[event.get("index", 0)] = {
                                "id": block.get("id", ""),
                                "name": block.get("name", ""),
                                "json": "",
                            }

                    elif kind == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            piece = delta.get("text") or ""
                            text_parts.append(piece)
                            yield TextDelta(step=0, text=piece)
                        elif delta.get("type") == "thinking_delta":
                            yield ReasoningDelta(
                                step=0, text=delta.get("thinking") or ""
                            )
                        elif delta.get("type") == "input_json_delta":
                            index = event.get("index", 0)
                            fragment = delta.get("partial_json") or ""
                            if index in blocks:
                                blocks[index]["json"] += fragment
                                yield ToolCallDelta(
                                    step=0, index=index,
                                    name=blocks[index]["name"],
                                    arguments_fragment=fragment,
                                )

                    elif kind == "message_delta":
                        raw = event.get("usage") or {}
                        completion = raw.get("output_tokens", 0)
                        usage = Usage(
                            step=0,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion,
                            total_tokens=prompt_tokens + completion,
                        )
                        yield usage

                    elif kind == "error":
                        detail = (event.get("error") or {}).get("message", "")
                        raise ModelError(f"{self.model} streamed an error: {detail}")

        except httpx.TimeoutException as e:
            raise Retryable(f"Stream from {self.model} timed out") from e
        except httpx.HTTPError as e:
            raise ModelError(f"Could not reach {self.base_url}: {e}") from e

        calls = tuple(
            ToolCall(
                id=entry["id"] or f"call_{index}",
                name=entry["name"],
                arguments=_parse_arguments(entry["json"] or "{}", entry["name"]),
            )
            for index, entry in sorted(blocks.items())
            if entry["name"]
        )

        yield Message(
            role="assistant",
            content="".join(text_parts).strip(),
            tool_calls=calls,
            usage=usage,
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def anthropic(model: str = "claude-opus-5-5", api_key: str | None = None,
              **kwargs: Any) -> Anthropic:
    """Claude. See platform.claude.com for current model ids."""
    return Anthropic(model=model, api_key=api_key or "", **kwargs)


def openai(model: str, api_key: str | None = None, **kwargs: Any) -> OpenAICompatible:
    """OpenAI itself."""
    return OpenAICompatible(
        model=model,
        base_url="https://api.openai.com/v1",
        api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
        **kwargs,
    )


def azure(deployment: str, endpoint: str, api_key: str | None = None,
          api_version: str = "2024-10-21", **kwargs: Any) -> OpenAICompatible:
    """Azure OpenAI.

    Azure puts the deployment in the path and the key in `api-key`, so the
    URL is built differently from every other provider:

        azure("gpt-4o", endpoint="https://my-resource.openai.azure.com")
    """
    base = endpoint.rstrip("/")
    return OpenAICompatible(
        model=deployment,
        base_url=f"{base}/openai/deployments/{deployment}",
        api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY", ""),
        auth_header="api-key",
        auth_prefix="",
        extra_query={"api-version": api_version},
        **kwargs,
    )
