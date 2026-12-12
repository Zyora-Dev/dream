"""The Anthropic adapter, checked against the documented wire format.

This adapter has not been run against the live API. Every test below
encodes a shape from Anthropic's own documentation, so a mismatch shows up
here rather than on a user's first request.
"""

import json

import httpx
import pytest

from dragon.adapters import Anthropic, ModelError, Retryable, anthropic, azure, openai
from dragon.events import ReasoningDelta, TextDelta, ToolCallDelta
from dragon.messages import ToolCall, ToolResult, assistant, system, tool, user


def adapter(handler, **kwargs):
    a = Anthropic(api_key="test-key", **kwargs)
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return a


def reply(*blocks, usage=None):
    body = {"content": list(blocks), "stop_reason": "end_turn"}
    if usage:
        body["usage"] = usage
    return body


# -- the request shape ----------------------------------------------------

async def test_the_system_prompt_is_a_top_level_field():
    """Anthropic takes `system` outside messages, unlike OpenAI."""
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    await adapter(handler).generate(
        [system("Be terse."), user("hi")], []
    )

    assert seen["system"] == "Be terse."
    assert [m["role"] for m in seen["messages"]] == ["user"]


async def test_several_system_messages_are_joined():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    await adapter(handler).generate(
        [system("One."), system("Two."), user("hi")], []
    )
    assert seen["system"] == "One.\n\nTwo."


def test_auth_uses_x_api_key_not_bearer():
    """Anthropic authenticates with x-api-key, not a bearer token."""
    headers = Anthropic(api_key="test-key").client.headers

    assert headers["x-api-key"] == "test-key"
    assert headers["anthropic-version"]
    assert "authorization" not in headers


def test_the_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert Anthropic().api_key == "from-env"


async def test_tools_use_input_schema_not_parameters():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    schemas = [{"name": "f", "description": "d",
                "parameters": {"type": "object", "properties": {}}}]
    await adapter(handler).generate([user("hi")], schemas)

    sent = seen["tools"][0]
    assert sent["name"] == "f"
    assert "input_schema" in sent, "Anthropic calls it input_schema"
    assert "parameters" not in sent


async def test_a_tool_call_is_a_block_inside_assistant_content():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    history = [
        user("weather?"),
        assistant(tool_calls=(ToolCall(id="tu_1", name="get_weather",
                                       arguments={"city": "Chennai"}),)),
        tool((ToolResult(call_id="tu_1", name="get_weather", content="18C"),)),
    ]
    await adapter(handler).generate(history, [])

    blocks = seen["messages"][1]["content"]
    assert blocks[0]["type"] == "tool_use"
    assert blocks[0]["id"] == "tu_1"
    assert blocks[0]["input"] == {"city": "Chennai"}, "input is an object"


async def test_tool_results_go_in_one_user_message():
    """Splitting them teaches the model to stop calling tools in parallel."""
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    history = [
        user("go"),
        assistant(tool_calls=(
            ToolCall(id="tu_1", name="f", arguments={}),
            ToolCall(id="tu_2", name="g", arguments={}),
        )),
        tool((
            ToolResult(call_id="tu_1", name="f", content="one"),
            ToolResult(call_id="tu_2", name="g", content="two"),
        )),
    ]
    await adapter(handler).generate(history, [])

    results = seen["messages"][2]
    assert results["role"] == "user", "a tool_result is a user message"
    assert len(results["content"]) == 2, "both results in one message"
    assert results["content"][0]["tool_use_id"] == "tu_1"


async def test_a_failed_tool_is_marked_is_error():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    history = [
        user("go"),
        assistant(tool_calls=(ToolCall(id="tu_1", name="f", arguments={}),)),
        tool((ToolResult(call_id="tu_1", name="f", content="boom", ok=False),)),
    ]
    await adapter(handler).generate(history, [])

    assert seen["messages"][2]["content"][0]["is_error"] is True


async def test_empty_messages_are_dropped():
    """Anthropic rejects a message whose content is an empty string."""
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=reply({"type": "text", "text": "ok"}))

    await adapter(handler).generate([user("hi"), assistant("")], [])
    assert all(m["content"] for m in seen["messages"])


# -- the response shape ---------------------------------------------------

async def test_text_blocks_are_joined():
    def handler(request):
        return httpx.Response(200, json=reply(
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"},
        ))

    assert (await adapter(handler).generate([user("hi")], [])).content == "Hello world"


async def test_a_tool_use_block_becomes_a_tool_call():
    def handler(request):
        return httpx.Response(200, json=reply({
            "type": "tool_use", "id": "tu_1", "name": "get_weather",
            "input": {"city": "Chennai"},
        }))

    message = await adapter(handler).generate([user("hi")], [])
    assert message.wants_tools
    assert message.tool_calls[0].id == "tu_1"
    # Arguments arrive parsed, unlike OpenAI's JSON string.
    assert message.tool_calls[0].arguments == {"city": "Chennai"}


async def test_thinking_blocks_are_ignored():
    def handler(request):
        return httpx.Response(200, json=reply(
            {"type": "thinking", "thinking": "working on it"},
            {"type": "text", "text": "the answer"},
        ))

    assert (await adapter(handler).generate([user("hi")], [])).content == "the answer"


async def test_usage_is_reported():
    def handler(request):
        return httpx.Response(200, json=reply(
            {"type": "text", "text": "ok"},
            usage={"input_tokens": 100, "output_tokens": 25},
        ))

    usage = (await adapter(handler).generate([user("hi")], [])).usage
    assert usage.prompt_tokens == 100
    assert usage.total_tokens == 125


# -- errors ---------------------------------------------------------------

async def test_rate_limits_and_server_errors_are_retryable():
    for status in (429, 500, 529):
        def handler(request, s=status):
            return httpx.Response(s, text="busy")
        with pytest.raises(Retryable):
            await adapter(handler).generate([user("hi")], [])


async def test_auth_failures_are_not_retried():
    def handler(request):
        return httpx.Response(401, text="invalid key")
    with pytest.raises(ModelError) as e:
        await adapter(handler).generate([user("hi")], [])
    assert not isinstance(e.value, Retryable)


async def test_a_missing_key_says_what_to_set(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    a = Anthropic()
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY is not set"):
        await a.generate([user("hi")], [])


# -- streaming ------------------------------------------------------------

def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
                   for e in events).encode()


def streaming(body, status=200):
    def handler(request):
        return httpx.Response(status, content=body,
                              headers={"content-type": "text/event-stream"})
    a = Anthropic(api_key="test-key")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return a


async def collect(a):
    return [x async for x in a.stream([user("hi")], [])]


async def test_text_deltas_stream():
    body = sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 10}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "message_delta", "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    )
    items = await collect(streaming(body))

    assert [i.text for i in items if isinstance(i, TextDelta)] == ["Hel", "lo"]
    assert items[-1].content == "Hello"
    assert items[-1].usage.total_tokens == 15


async def test_tool_input_is_reassembled_from_partial_json():
    body = sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": '{"city"'}},
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": ': "Chennai"}'}},
        {"type": "message_stop"},
    )
    items = await collect(streaming(body))

    assert [i for i in items if isinstance(i, ToolCallDelta)]
    assert items[-1].tool_calls[0].arguments == {"city": "Chennai"}


async def test_thinking_deltas_are_a_separate_event():
    body = sse(
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "thinking_delta", "thinking": "hmm"}},
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "text_delta", "text": "answer"}},
        {"type": "message_stop"},
    )
    items = await collect(streaming(body))

    assert [i.text for i in items if isinstance(i, ReasoningDelta)] == ["hmm"]
    assert items[-1].content == "answer", "thinking must not leak into the reply"


async def test_a_streamed_error_event_raises():
    body = sse({"type": "error", "error": {"message": "overloaded"}})
    with pytest.raises(ModelError, match="overloaded"):
        await collect(streaming(body))


async def test_streaming_sets_the_stream_flag():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse({"type": "message_stop"}))

    a = Anthropic(api_key="k")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await collect(a)
    assert seen["stream"] is True


# -- the presets ----------------------------------------------------------

def test_anthropic_preset():
    a = anthropic("claude-opus-5-5", api_key="k")
    assert a.base_url == "https://api.anthropic.com/v1"
    assert a.model == "claude-opus-5-5"


def test_openai_preset():
    a = openai("gpt-4o", api_key="k")
    assert a.base_url == "https://api.openai.com/v1"
    assert a.auth_header == "Authorization"


def test_azure_puts_the_deployment_in_the_path():
    """Azure is the one OpenAI-compatible provider with a different URL."""
    a = azure("my-deployment", endpoint="https://res.openai.azure.com", api_key="k")
    assert a.base_url == "https://res.openai.azure.com/openai/deployments/my-deployment"
    assert a.auth_header == "api-key", "Azure does not use Authorization"
    assert a.auth_prefix == ""
    assert a.extra_query["api-version"]


async def test_azure_sends_the_api_version_as_a_query_parameter():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    a = azure("dep", endpoint="https://res.openai.azure.com", api_key="k")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await a.generate([user("hi")], [])

    assert "api-version=" in seen["url"]
    assert "/openai/deployments/dep/chat/completions" in seen["url"]
