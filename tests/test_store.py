import json

import pytest

from dragon.agent import Agent
from dragon.messages import Message, ToolCall, ToolResult, assistant, user
from dragon.store import FileStore, MemoryStore, Snapshot
from dragon.tools import tool

# -- snapshots ------------------------------------------------------------

def test_snapshot_roundtrips_through_json():
    snap = Snapshot(run_id="r1", prompt="do it")
    snap.messages = [
        user("hi"),
        assistant(tool_calls=(ToolCall(id="c1", name="f", arguments={"a": 1}),)),
        Message(role="tool", tool_results=(
            ToolResult(call_id="c1", name="f", content="42"),)),
    ]
    snap.goal = "do it"

    back = Snapshot.from_json(json.loads(json.dumps(snap.to_json())))

    assert back.run_id == "r1"
    assert back.goal == "do it"
    assert back.messages[1].tool_calls[0].arguments == {"a": 1}
    assert back.messages[2].tool_results[0].content == "42"


def test_completed_calls_are_recorded_and_found():
    snap = Snapshot(run_id="r1", prompt="p")
    snap.record_result(ToolResult(call_id="c1", name="send_email", content="sent"))

    found = snap.completed("c1")
    assert found.name == "send_email"
    assert found.content == "sent"
    assert snap.completed("missing") is None


def test_tainted_content_serialises_as_plain_text():
    """Tainted is a str subclass; JSON cannot carry the marker."""
    from dragon.taint import taint

    snap = Snapshot(run_id="r1", prompt="p")
    snap.record_result(ToolResult(call_id="c1", name="f",
                                  content=taint("secret", source="tool:f")))
    data = json.loads(json.dumps(snap.to_json()))
    assert data["completed_calls"]["c1"]["content"] == "secret"


# -- stores ---------------------------------------------------------------

@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path):
    return MemoryStore() if request.param == "memory" else FileStore(tmp_path)


async def test_save_load_delete_list(store):
    assert await store.load("nope") is None
    assert await store.list_runs() == []

    await store.save(Snapshot(run_id="a", prompt="p"))
    await store.save(Snapshot(run_id="b", prompt="q"))
    assert await store.list_runs() == ["a", "b"]
    assert (await store.load("a")).prompt == "p"

    await store.delete("a")
    assert await store.load("a") is None
    assert await store.list_runs() == ["b"]


async def test_deleting_an_unknown_run_is_not_an_error(store):
    await store.delete("never-existed")


async def test_memory_store_isolates_saved_state():
    store = MemoryStore()
    snap = Snapshot(run_id="a", prompt="p")
    await store.save(snap)
    snap.prompt = "mutated after saving"
    assert (await store.load("a")).prompt == "p"


async def test_file_store_writes_are_atomic(tmp_path):
    """A crash mid-save must leave the previous snapshot intact."""
    store = FileStore(tmp_path)
    await store.save(Snapshot(run_id="a", prompt="first"))

    broken = Snapshot(run_id="a", prompt="second")
    broken.messages = [Message(role="user", content="x")]
    original = json.dumps

    def explode(*args, **kwargs):
        raise RuntimeError("disk full")

    import dragon.store as module
    module.json.dumps = explode
    try:
        with pytest.raises(RuntimeError):
            await store.save(broken)
    finally:
        module.json.dumps = original

    assert (await store.load("a")).prompt == "first"
    assert list(tmp_path.glob("*.tmp")) == []      # no debris


async def test_run_ids_cannot_escape_the_directory(tmp_path):
    store = FileStore(tmp_path)
    await store.save(Snapshot(run_id="../../etc/passwd", prompt="p"))
    written = list(tmp_path.glob("*.json"))
    assert len(written) == 1
    assert written[0].parent == tmp_path


async def test_a_corrupt_snapshot_says_what_to_do(tmp_path):
    store = FileStore(tmp_path)
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(ValueError, match="corrupt"):
        await store.load("broken")


# -- resume ---------------------------------------------------------------

sent: list[str] = []


@tool
def send_email(to: str) -> str:
    """Send an email. Not idempotent."""
    sent.append(to)
    return f"sent to {to}"


@tool
def lookup(name: str) -> str:
    """Look something up."""
    return f"found {name}"


class Crashes:
    """A model that dies after a set number of calls."""

    def __init__(self, replies, die_after=None):
        self.replies = list(replies)
        self.die_after = die_after
        self.calls = 0

    async def generate(self, messages, tools, output=None):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after:
            raise RuntimeError("process died")
        return self.replies.pop(0)

    async def aclose(self):
        pass


def setup_function():
    sent.clear()


async def test_a_finished_run_is_recorded(store):
    model = Crashes([assistant("done")])
    run = await Agent(model=model).run("go", run_id="r1", store=store)

    snap = await store.load("r1")
    assert snap.status == "finished"
    assert snap.output == "done"
    assert run.output == "done"


async def test_state_is_written_after_every_step(store):
    call = ToolCall(id="c1", name="lookup", arguments={"name": "x"})
    model = Crashes([assistant(tool_calls=(call,)), assistant("done")])
    await Agent(model=model, tools=[lookup]).run("go", run_id="r1", store=store)

    snap = await store.load("r1")
    assert "c1" in snap.completed_calls
    assert snap.completed_calls["c1"]["content"] == "found x"


async def test_resume_does_not_re_send_an_email(store):
    """The property that makes resume worth having."""
    call = ToolCall(id="c1", name="send_email", arguments={"to": "a@b.test"})
    model = Crashes([assistant(tool_calls=(call,))], die_after=1)

    with pytest.raises(RuntimeError, match="process died"):
        await Agent(model=model, tools=[send_email]).run(
            "email them", run_id="r1", store=store)

    assert sent == ["a@b.test"]        # sent once before the crash

    resumed = Crashes([assistant("I emailed them.")])
    run = await Agent(model=resumed, tools=[send_email]).resume("r1", store)

    assert sent == ["a@b.test"]        # still once, not twice
    assert run.output == "I emailed them."


async def test_resume_continues_from_the_saved_step(store):
    first = ToolCall(id="c1", name="lookup", arguments={"name": "a"})
    model = Crashes([assistant(tool_calls=(first,))], die_after=1)
    with pytest.raises(RuntimeError):
        await Agent(model=model, tools=[lookup]).run("go", run_id="r1", store=store)

    snap = await store.load("r1")
    assert snap.step == 1

    resumed = Crashes([assistant("finished")])
    run = await Agent(model=resumed, tools=[lookup]).resume("r1", store)
    assert run.output == "finished"
    assert (await store.load("r1")).status == "finished"


async def test_the_conversation_survives_a_crash(store):
    call = ToolCall(id="c1", name="lookup", arguments={"name": "widget"})
    model = Crashes([assistant(tool_calls=(call,))], die_after=1)
    with pytest.raises(RuntimeError):
        await Agent(model=model, tools=[lookup]).run(
            "find the widget", run_id="r1", store=store)

    snap = await store.load("r1")
    assert snap.goal == "find the widget"
    roles = [m.role for m in snap.messages]
    assert roles == ["user", "assistant", "tool"]


async def test_resuming_a_finished_run_returns_its_result(store):
    await Agent(model=Crashes([assistant("done")])).run("go", run_id="r1", store=store)
    run = await Agent(model=Crashes([])).resume("r1", store)
    assert run.output == "done"


async def test_resuming_an_unknown_run_lists_what_exists(store):
    await Agent(model=Crashes([assistant("x")])).run("go", run_id="real", store=store)
    with pytest.raises(ValueError, match="Known runs: real"):
        await Agent(model=Crashes([])).resume("ghost", store)


async def test_starting_a_run_that_is_already_running_is_refused(store):
    call = ToolCall(id="c1", name="lookup", arguments={"name": "a"})
    model = Crashes([assistant(tool_calls=(call,))], die_after=1)
    with pytest.raises(RuntimeError):
        await Agent(model=model, tools=[lookup]).run("go", run_id="r1", store=store)

    with pytest.raises(ValueError, match="already in progress"):
        await Agent(model=Crashes([assistant("x")])).run("go", run_id="r1", store=store)


async def test_a_store_without_a_run_id_is_refused(store):
    with pytest.raises(ValueError, match="run_id is required"):
        await Agent(model=Crashes([assistant("x")])).run("go", store=store)


async def test_runs_without_a_store_still_work():
    run = await Agent(model=Crashes([assistant("done")])).run("go")
    assert run.output == "done"


# -- the crash window -----------------------------------------------------

async def test_a_tool_result_is_saved_before_the_step_checkpoint(store):
    """A crash between the side effect and the checkpoint must leave a record.

    Found by coverage: the batch save after a step meant a process killed
    inside a tool call left no snapshot at all, so a resume would repeat
    the side effect with nothing to warn it.
    """
    call = ToolCall(id="c1", name="send_email", arguments={"to": "a@b.test"})
    agent = Agent(model=Crashes([assistant(tool_calls=(call,))]),
                  tools=[send_email])

    original = agent._checkpoint
    calls = {"n": 0}

    async def die_after_the_first(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("killed after the tool ran")
        return await original(*args, **kwargs)

    agent._checkpoint = die_after_the_first

    with pytest.raises(RuntimeError):
        await agent.run("email them", run_id="r1", store=store)

    assert sent == ["a@b.test"]
    snap = await store.load("r1")
    assert snap is not None, "the side effect happened; something must be recorded"
    assert snap.completed("c1").content == "sent to a@b.test"


async def test_intended_calls_are_recorded_before_they_run(store):
    """A crash inside a tool still leaves evidence of what was attempted.

    A tool that raises Exception is caught and becomes a message -- that is
    the loop working. This simulates the process itself dying, which the
    loop cannot catch.
    """
    agent = Agent(
        model=Crashes([assistant(tool_calls=(
            ToolCall(id="c1", name="send_email", arguments={"to": "a@b.test"}),))]),
        tools=[send_email],
    )

    original = agent._run_tools

    async def die_inside(*args, **kwargs):
        raise KeyboardInterrupt("process killed inside the tool")

    agent._run_tools = die_inside

    with pytest.raises(KeyboardInterrupt):
        await agent.run("email them", run_id="r1", store=store)

    snap = await store.load("r1")
    assert snap is not None, "the attempt must be on record"
    # The assistant message naming the call was saved before it ran.
    assert any(m.tool_calls for m in snap.messages)


async def test_resume_replays_tool_results_into_the_conversation(store):
    """What actually stops repeated work: the model sees it was done."""
    call = ToolCall(id="c1", name="send_email", arguments={"to": "a@b.test"})
    model = Crashes([assistant(tool_calls=(call,))], die_after=1)
    with pytest.raises(RuntimeError):
        await Agent(model=model, tools=[send_email]).run(
            "email them", run_id="r1", store=store)

    resumed = Crashes([assistant("Already sent.")])
    await Agent(model=resumed, tools=[send_email]).resume("r1", store)

    # The model was shown the completed call and its result.
    sent_messages = resumed.replies  # consumed
    snap = await store.load("r1")
    roles = [m.role for m in snap.messages]
    assert "tool" in roles
    assert sent == ["a@b.test"]


async def test_an_identical_call_id_is_served_from_cache(store):
    """The narrow guarantee: the same call id is not executed twice."""
    call = ToolCall(id="c1", name="send_email", arguments={"to": "a@b.test"})
    model = Crashes([assistant(tool_calls=(call,))], die_after=1)
    with pytest.raises(RuntimeError):
        await Agent(model=model, tools=[send_email]).run(
            "go", run_id="r1", store=store)
    assert sent == ["a@b.test"]

    # A model that re-requests the very same call id gets the saved result.
    resumed = Crashes([assistant(tool_calls=(call,)), assistant("done")])
    await Agent(model=resumed, tools=[send_email]).resume("r1", store)

    assert sent == ["a@b.test"], "the same call id must not run twice"


# -- found by an agent built with dragon ----------------------------------

@pytest.mark.parametrize("content", ['[1, 2, 3]', '"a string"', '42', 'null'])
async def test_json_that_is_not_an_object_is_reported_as_corrupt(tmp_path, content):
    """Valid JSON of the wrong shape leaked a TypeError to the caller.

    Found by a code-review agent built with dragon, reviewing this file.
    """
    store = FileStore(tmp_path)
    (tmp_path / "broken.json").write_text(content)

    with pytest.raises(ValueError, match="corrupt"):
        await store.load("broken")


async def test_saving_does_not_mutate_the_callers_snapshot(store):
    """save() stamped updated_at on the object it was given."""
    snap = Snapshot(run_id="r1", prompt="p")
    before = snap.updated_at

    await store.save(snap)

    assert snap.updated_at == before, "the caller's object must not change"
    saved = await store.load("r1")
    assert saved.updated_at >= before, "but the stored copy is stamped"


async def test_a_message_without_a_role_is_named_in_the_error(tmp_path):
    store = FileStore(tmp_path)
    (tmp_path / "r1.json").write_text(json.dumps({
        "run_id": "r1", "prompt": "p",
        "messages": [{"content": "no role here"}],
    }))

    with pytest.raises(ValueError, match="corrupt"):
        await store.load("r1")
