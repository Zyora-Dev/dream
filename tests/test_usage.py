import json

import httpx
import pytest

from dragon.adapters import OpenAICompatible
from dragon.agent import Agent
from dragon.events import Usage
from dragon.messages import Message, ToolCall, assistant, user
from dragon.tools import tool


# -- arithmetic -----------------------------------------------------------

def test_usage_adds():
    a = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    b = Usage(prompt_tokens=20, completion_tokens=8, total_tokens=28)
    total = a + b
    assert total.prompt_tokens == 30
    assert total.completion_tokens == 13
    assert total.total_tokens == 43
    assert total.calls == 2


def test_adding_none_is_a_no_op():
    """A provider that reports nothing must not break accumulation."""
    a = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert (a + None).total_tokens == 15
    assert sum([a, None, a], Usage()).total_tokens == 30


def test_tokens_is_computed_when_no_total_is_reported():
    u = Usage(prompt_tokens=10, completion_tokens=5)       # no total_tokens
    assert u.tokens == 15
    # When the provider does report one, trust it over the sum.
    assert Usage(prompt_tokens=10, completion_tokens=5, total_tokens=99).tokens == 99


def test_cost_uses_rates_you_supply():
    u = Usage(prompt_tokens=1_000_000, completion_tokens=500_000)
    assert u.cost(prompt_per_million=0.5, completion_per_million=2.0) == 1.5


def test_usage_prints_readably():
    text = str(Usage(prompt_tokens=505, completion_tokens=249,
                     total_tokens=754, calls=2))
    assert "754" in text and "505" in text and "249" in text


# -- the adapter ----------------------------------------------------------

def adapter(payload):
    def handler(request):
        return httpx.Response(200, json=payload)
    a = OpenAICompatible(model="m", base_url="https://x.test/v1")
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return a


async def test_non_streaming_usage_is_no_longer_discarded():
    """The bug this module fixes: agent.run() reported no tokens at all."""
    a = adapter({
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"prompt_tokens": 19, "completion_tokens": 3, "total_tokens": 22},
    })
    reply = await a.generate([user("hi")], [])
    assert reply.usage.total_tokens == 22
    assert reply.usage.prompt_tokens == 19


async def test_a_provider_that_reports_nothing_gives_none():
    a = adapter({"choices": [{"message": {"content": "hi"}}]})
    assert (await a.generate([user("hi")], [])).usage is None


# -- the loop -------------------------------------------------------------

class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)

    async def generate(self, messages, tools, output=None):
        return self.replies.pop(0)

    async def aclose(self):
        pass


def with_usage(message, prompt, completion):
    return Message(
        role=message.role,
        content=message.content,
        tool_calls=message.tool_calls,
        usage=Usage(prompt_tokens=prompt, completion_tokens=completion,
                    total_tokens=prompt + completion),
    )


@tool
def lookup(name: str) -> str:
    """Look something up."""
    return f"found {name}"


async def test_run_totals_usage_across_steps():
    call = ToolCall(id="c1", name="lookup", arguments={"name": "x"})
    model = FakeModel([
        with_usage(assistant(tool_calls=(call,)), 100, 20),
        with_usage(assistant("done"), 150, 30),
    ])
    run = await Agent(model=model, tools=[lookup]).run("go")

    assert run.usage.prompt_tokens == 250
    assert run.usage.completion_tokens == 50
    assert run.usage.total_tokens == 300
    assert run.model_calls == 2


async def test_usage_is_attributed_per_step():
    call = ToolCall(id="c1", name="lookup", arguments={"name": "x"})
    model = FakeModel([
        with_usage(assistant(tool_calls=(call,)), 100, 20),
        with_usage(assistant("done"), 150, 30),
    ])
    run = await Agent(model=model, tools=[lookup]).run("go")

    assert run.steps[0].usage.total_tokens == 120
    assert run.steps[1].usage.total_tokens == 180


async def test_usage_is_zero_when_the_provider_is_silent():
    run = await Agent(model=FakeModel([assistant("done")])).run("go")
    assert run.usage.total_tokens == 0
    assert run.usage.tokens == 0
    assert run.steps[0].usage is None


async def test_a_run_that_hits_the_step_limit_still_reports_usage():
    call = ToolCall(id="c1", name="lookup", arguments={"name": "x"})
    model = FakeModel([with_usage(assistant(tool_calls=(call,)), 10, 5)] * 5)
    run = await Agent(model=model, tools=[lookup], max_steps=3).run("go")

    assert run.stopped_at_limit
    assert run.usage.total_tokens == 45       # three calls at 15
    assert run.model_calls == 3


async def test_repair_rounds_are_counted():
    """Structured-output repairs cost tokens and must not vanish."""
    from pydantic import BaseModel

    class Out(BaseModel):
        n: int

    model = FakeModel([
        with_usage(assistant('{"n":"not a number"}'), 100, 10),
        with_usage(assistant('{"n":42}'), 120, 12),
    ])
    run = await Agent(model=model).run("extract", output=Out)

    assert run.value.n == 42
    # Both the failed attempt and the repair are counted.
    assert run.usage.total_tokens == 242


async def test_cost_is_computed_from_a_real_run():
    model = FakeModel([with_usage(assistant("done"), 1_000_000, 1_000_000)])
    run = await Agent(model=model).run("go")
    assert run.usage.cost(prompt_per_million=1.0, completion_per_million=3.0) == 4.0
