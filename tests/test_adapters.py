import json

import httpx
import pytest

from dragon.adapters import ModelError, OpenAICompatible, Retryable, fireworks, sarvam
from dragon.messages import ToolCall, ToolResult, assistant, tool, user


def make(handler, **kwargs):
    adapter = OpenAICompatible(model="m", base_url="https://x.test/v1", api_key="k", **kwargs)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return adapter


async def test_plain_reply_is_decoded():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    msg = await make(handler).generate([user("hi")], [])
    assert msg.role == "assistant"
    assert msg.content == "hello"
    assert not msg.wants_tools


async def test_tool_call_arguments_are_parsed_from_json_string():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city": "Chennai"}'}}]}}]})

    msg = await make(handler).generate([user("hi")], [])
    assert msg.wants_tools
    assert msg.tool_calls[0].arguments == {"city": "Chennai"}


async def test_malformed_tool_arguments_raise_value_error():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {
            "tool_calls": [{"id": "c1", "function": {
                "name": "f", "arguments": "{not json"}}]}}]})

    with pytest.raises(ValueError, match="not valid JSON"):
        await make(handler).generate([user("hi")], [])


async def test_rate_limit_and_5xx_are_retryable():
    for status in (429, 500, 503):
        def handler(request, s=status):
            return httpx.Response(s, text="busy")
        with pytest.raises(Retryable):
            await make(handler).generate([user("hi")], [])


async def test_auth_failure_is_not_retryable():
    # Sarvam returns 403 where others return 401; neither should be retried.
    for status in (401, 403, 400):
        def handler(request, s=status):
            return httpx.Response(s, text="denied")
        with pytest.raises(ModelError) as e:
            await make(handler).generate([user("hi")], [])
        assert not isinstance(e.value, Retryable)


async def test_timeout_is_retryable():
    def handler(request):
        raise httpx.TimeoutException("slow")
    with pytest.raises(Retryable, match="timed out"):
        await make(handler).generate([user("hi")], [])


async def test_tools_are_sent_in_openai_shape():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    schemas = [{"name": "f", "description": "d", "parameters": {"type": "object"}}]
    await make(handler).generate([user("hi")], schemas)
    assert seen["tools"][0]["type"] == "function"
    assert seen["tools"][0]["function"]["name"] == "f"
    assert seen["tool_choice"] == "auto"
    assert seen["max_tokens"] == 4096   # always sent: Sarvam does not default it


async def test_tool_results_become_separate_messages():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    history = [
        user("hi"),
        assistant(tool_calls=(ToolCall(id="c1", name="f", arguments={"a": 1}),)),
        tool((ToolResult(call_id="c1", name="f", content="42"),)),
    ]
    await make(handler).generate(history, [])
    encoded = seen["messages"]
    assert encoded[1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert encoded[2] == {"role": "tool", "tool_call_id": "c1", "content": "42"}


async def test_empty_choices_is_an_error():
    def handler(request):
        return httpx.Response(200, json={"choices": []})
    with pytest.raises(ModelError, match="No choices"):
        await make(handler).generate([user("hi")], [])


def test_provider_helpers_configure_auth_correctly():
    f = fireworks("accounts/fireworks/models/x", api_key="fk")
    assert f.base_url == "https://api.fireworks.ai/inference/v1"
    assert f.auth_header == "Authorization"
    assert f.auth_prefix == "Bearer "

    s = sarvam("sarvam-105b", api_key="sk")
    assert s.base_url == "https://api.sarvam.ai/v2"
    assert s.auth_header == "api-subscription-key"
    assert s.auth_prefix == ""


async def test_content_whitespace_is_stripped():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "\n\n  hello  \n"}}]})
    msg = await make(handler).generate([user("hi")], [])
    assert msg.content == "hello"


# -- truncation -----------------------------------------------------------

async def test_a_reply_truncated_before_any_text_is_an_error():
    """The bug a real agent found: an empty answer, silently returned.

    Reasoning tokens count against max_tokens. Reviewing a 10KB file,
    sarvam-105b spent the whole budget thinking and returned content=""
    with finish_reason "length" -- at 4,096 tokens and again at 16,000.
    dragon reported success with an empty string.
    """
    from dragon.adapters import Truncated

    def handler(request):
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length",
            "message": {"content": "", "reasoning_content": "x" * 14_000},
        }]})

    with pytest.raises(Truncated) as e:
        await make(handler).generate([user("hi")], [])

    message = str(e.value)
    assert "max_tokens" in message
    assert "14,000 characters of reasoning" in message
    assert "'none'" in message, "only 'none' actually stops the reasoning"
    assert "low" in message, "it should say why 'low' is not the answer"


async def test_truncation_is_not_retried():
    """The same request truncates again; retrying only costs money."""
    from dragon.adapters import ModelError, Retryable, Truncated

    assert issubclass(Truncated, ModelError)
    assert not issubclass(Truncated, Retryable)


async def test_a_truncated_reply_that_still_said_something_is_kept():
    """Partial text is better than an exception the user cannot act on."""
    def handler(request):
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length",
            "message": {"content": "Here is what I found so far"},
        }]})

    message = await make(handler).generate([user("hi")], [])
    assert message.content == "Here is what I found so far"


async def test_a_normal_finish_is_unaffected():
    def handler(request):
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": "done"}}]})

    assert (await make(handler).generate([user("hi")], [])).content == "done"


async def test_truncation_is_detected_when_streaming():
    from dragon.adapters import Truncated

    body = (b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            b"data: [DONE]\n\n")

    def handler(request):
        return httpx.Response(200, content=body)

    a = OpenAICompatible(model="m", base_url="https://x.test/v1")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(Truncated):
        [x async for x in a.stream([user("hi")], [])]
