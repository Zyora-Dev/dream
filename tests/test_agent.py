import asyncio

import pytest

from dragon.adapters import ModelError, Retryable
from dragon.agent import Agent
from dragon.messages import Message, ToolCall, assistant
from dragon.tools import ToolError, tool


class FakeModel:
    """Replays a scripted list of replies, recording what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def generate(self, messages, tools, output=None):
        self.calls.append((list(messages), tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def aclose(self):
        pass


def call(name, **arguments):
    return assistant(tool_calls=(ToolCall(id="c1", name=name, arguments=arguments),))


@tool
def get_weather(city: str) -> str:
    """Look up the weather."""
    return f"18 degrees in {city}"


@tool
def explodes() -> str:
    """Always raises an unexpected error."""
    raise RuntimeError("kaboom")


@tool
def expected_failure() -> str:
    """Raises a ToolError, the recoverable kind."""
    raise ToolError("no such user")


@tool
async def slow() -> str:
    """Takes longer than the timeout."""
    await asyncio.sleep(5)
    return "done"


async def test_plain_answer_without_tools():
    agent = Agent(model=FakeModel([assistant("hello")]))
    run = await agent.run("hi")
    assert run.output == "hello"
    assert len(run.steps) == 1
    assert not run.stopped_at_limit


async def test_tool_is_called_and_result_fed_back():
    model = FakeModel([call("get_weather", city="Chennai"), assistant("It is 18 degrees.")])
    run = await Agent(model=model, tools=[get_weather]).run("weather?")

    assert run.output == "It is 18 degrees."
    assert run.steps[0].results[0].content == "18 degrees in Chennai"
    # The second model call must include the tool result.
    second_call_messages = model.calls[1][0]
    assert any(m.role == "tool" for m in second_call_messages)


async def test_unknown_tool_is_reported_to_the_model_not_raised():
    model = FakeModel([call("nonexistent"), assistant("sorry")])
    run = await Agent(model=model, tools=[get_weather]).run("go")
    result = run.steps[0].results[0]
    assert result.ok is False
    assert "No tool named 'nonexistent'" in result.content
    assert "get_weather" in result.content      # tells the model what exists
    assert run.output == "sorry"


async def test_tool_exception_becomes_a_message():
    model = FakeModel([call("explodes"), assistant("recovered")])
    run = await Agent(model=model, tools=[explodes]).run("go")
    result = run.steps[0].results[0]
    assert result.ok is False
    assert "RuntimeError" in result.content and "kaboom" in result.content
    assert run.output == "recovered"


async def test_tool_error_is_passed_through_cleanly():
    model = FakeModel([call("expected_failure"), assistant("ok")])
    run = await Agent(model=model, tools=[expected_failure]).run("go")
    assert run.steps[0].results[0].content == "no such user"


async def test_bad_arguments_become_a_message():
    model = FakeModel([call("get_weather", wrong="x"), assistant("ok")])
    run = await Agent(model=model, tools=[get_weather]).run("go")
    result = run.steps[0].results[0]
    assert result.ok is False
    assert "Invalid arguments" in result.content


async def test_tool_timeout_becomes_a_message():
    model = FakeModel([call("slow"), assistant("ok")])
    run = await Agent(model=model, tools=[slow], tool_timeout=0.05).run("go")
    assert "timed out" in run.steps[0].results[0].content
    assert run.output == "ok"


async def test_malformed_tool_call_is_fed_back_for_correction():
    model = FakeModel([
        ValueError("Tool call 'f' had arguments that are not valid JSON"),
        assistant("fixed"),
    ])
    run = await Agent(model=model, tools=[get_weather]).run("go")
    assert run.steps[0].error is not None
    assert run.output == "fixed"


async def test_step_limit_stops_the_run():
    model = FakeModel([call("get_weather", city="X") for _ in range(10)])
    run = await Agent(model=model, tools=[get_weather], max_steps=3).run("go")
    assert run.stopped_at_limit
    assert len(run.steps) == 3


async def test_transient_model_failure_is_retried():
    model = FakeModel([Retryable("429"), Retryable("500"), assistant("ok")])
    run = await Agent(model=model, max_retries=3).run("go")
    assert run.output == "ok"


async def test_model_failure_propagates_after_retries():
    model = FakeModel([Retryable("429")] * 3)
    with pytest.raises(ModelError, match="failed after 3 attempts"):
        await Agent(model=model, max_retries=3).run("go")


async def test_parallel_tool_calls_run_concurrently():
    both = assistant(tool_calls=(
        ToolCall(id="a", name="get_weather", arguments={"city": "Chennai"}),
        ToolCall(id="b", name="get_weather", arguments={"city": "Delhi"}),
    ))
    model = FakeModel([both, assistant("done")])
    run = await Agent(model=model, tools=[get_weather]).run("go")
    results = run.steps[0].results
    assert len(results) == 2
    assert {r.call_id for r in results} == {"a", "b"}


async def test_instructions_become_the_system_message():
    model = FakeModel([assistant("ok")])
    await Agent(model=model, instructions="Be terse.").run("hi")
    sent = model.calls[0][0]
    assert sent[0].role == "system" and sent[0].content == "Be terse."


async def test_on_step_hook_observes_every_step():
    seen = []
    model = FakeModel([call("get_weather", city="X"), assistant("ok")])
    agent = Agent(model=model, tools=[get_weather], on_step=lambda s: seen.append(s.index))
    await agent.run("go")
    assert seen == [0, 1]


async def test_goal_is_preserved_in_the_conversation():
    model = FakeModel([assistant("ok")])
    run = await Agent(model=model).run("find the weather")
    assert run.conversation.goal == "find the weather"
