import json
import logging

import pytest

from dragon.agent import Agent
from dragon.logging import Logger, configure_logging, redact, shorten
from dragon.logging import logger as dragon_logger
from dragon.messages import ToolCall, assistant
from dragon.tools import tool


@pytest.fixture
def lines(caplog):
    caplog.set_level(logging.INFO, logger="dragon")
    dragon_logger.propagate = True
    yield caplog
    dragon_logger.propagate = False


class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)

    async def generate(self, messages, tools, output=None):
        return self.replies.pop(0) if self.replies else assistant("done")

    async def aclose(self):
        pass


@tool
def login(user: str, password: str) -> str:
    """Log in."""
    return "session started"


@tool
def search(query: str) -> str:
    """Search."""
    return "found 3 results"


# -- redaction ------------------------------------------------------------

@pytest.mark.parametrize("key", [
    "password", "api_key", "apikey", "secret", "token", "authorization",
    "private_key", "cvv", "session_token", "USER_PASSWORD",
])
def test_credential_shaped_keys_are_redacted(key):
    assert redact({key: "hunter2"})[key] == "[redacted]"


def test_ordinary_keys_are_kept():
    assert redact({"user": "priya", "city": "Chennai"}) == \
        {"user": "priya", "city": "Chennai"}


def test_redaction_recurses():
    data = {"outer": {"api_key": "sk-xyz"}, "list": [{"token": "abc"}]}
    cleaned = redact(data)
    assert cleaned["outer"]["api_key"] == "[redacted]"
    assert cleaned["list"][0]["token"] == "[redacted]"


def test_shorten_reports_the_real_size():
    out = shorten("x" * 5000, 50)
    assert len(out) < 120
    assert "5,000 chars" in out


def test_shorten_leaves_short_text_alone():
    assert shorten("hello", 50) == "hello"


def test_newlines_are_flattened():
    assert "\n" not in shorten("a\nb\nc", 50)


# -- what gets logged -----------------------------------------------------

async def test_a_run_logs_each_stage(lines):
    call = ToolCall(id="c1", name="search", arguments={"query": "dragons"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("found them")])

    await Agent(model=model, tools=[search], middleware=[Logger()]).run(
        "search", run_id="r1", store=None)

    text = lines.text
    for event in ("model.start", "model.done", "tool.start", "tool.done"):
        assert event in text


async def test_tool_arguments_are_redacted_in_the_log(lines):
    call = ToolCall(id="c1", name="login",
                    arguments={"user": "priya", "password": "hunter2"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("in")])

    await Agent(model=model, tools=[login], middleware=[Logger()]).run("log in")

    assert "hunter2" not in lines.text, "a credential must never reach a log"
    assert "[redacted]" in lines.text
    assert "priya" in lines.text        # the non-secret argument is useful


async def test_long_results_are_truncated(lines):
    @tool
    def big() -> str:
        """Return a lot."""
        return "x" * 100_000

    call = ToolCall(id="c1", name="big", arguments={})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("done")])

    await Agent(model=model, tools=[big], middleware=[Logger()]).run("go")

    assert len(lines.text) < 5_000
    assert "100,000 chars" in lines.text


async def test_json_mode_emits_parseable_lines(lines):
    call = ToolCall(id="c1", name="search", arguments={"query": "x"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("done")])

    await Agent(model=model, tools=[search],
                middleware=[Logger(json=True)]).run("go", run_id="r1", store=None)

    records = [json.loads(r.message) for r in lines.records]
    assert all("event" in r for r in records)
    assert {r["event"] for r in records} >= {"model.start", "tool.done"}
    assert all(r["run_id"] == "r1" for r in records)


async def test_the_run_id_appears_so_runs_can_be_told_apart(lines):
    await Agent(model=FakeModel([assistant("ok")]),
                middleware=[Logger()]).run("go", run_id="order-4471", store=None)
    assert "order-4471" in lines.text


async def test_timings_are_recorded(lines):
    call = ToolCall(id="c1", name="search", arguments={"query": "x"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("done")])
    await Agent(model=model, tools=[search], middleware=[Logger()]).run("go")
    assert "took=" in lines.text


async def test_a_failing_tool_is_logged_as_not_ok(lines):
    @tool
    def breaks() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    call = ToolCall(id="c1", name="breaks", arguments={})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("recovered")])

    await Agent(model=model, tools=[breaks], middleware=[Logger()]).run("go")
    assert "ok=False" in lines.text


async def test_arguments_and_results_can_be_switched_off(lines):
    call = ToolCall(id="c1", name="search", arguments={"query": "sensitive"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("done")])

    await Agent(model=model, tools=[search],
                middleware=[Logger(log_arguments=False,
                                   log_results=False)]).run("go")

    assert "sensitive" not in lines.text
    assert "found 3 results" not in lines.text
    assert "tool.start" in lines.text       # the call itself is still logged


async def test_logging_never_breaks_a_run(lines):
    """A logging bug must not end an agent."""
    class Broken(Logger):
        async def before_tool(self, ctx):
            raise RuntimeError("bug in the logger")

    call = ToolCall(id="c1", name="search", arguments={"query": "x"})
    model = FakeModel([assistant(tool_calls=(call,)), assistant("done")])

    run = await Agent(model=model, tools=[search],
                      middleware=[Broken()]).run("go")
    assert run.output == "done"


def test_configure_logging_sets_up_a_handler():
    configure_logging(level=logging.DEBUG)
    assert dragon_logger.handlers
    assert dragon_logger.level == logging.DEBUG
    dragon_logger.handlers = []
    dragon_logger.setLevel(logging.NOTSET)
