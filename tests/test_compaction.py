import pytest

from dragon.agent import Agent
from dragon.compaction import (
    CompactionResult, Compactor, ContentStore, conversation_tokens,
    estimate_tokens, fetch_tool,
)
from dragon.messages import Message, ToolCall, ToolResult, assistant, system, user
from dragon.tools import ToolError, tool


def tool_message(content: str, name: str = "read_file", call_id: str = "c1") -> Message:
    return Message(role="tool", tool_results=(
        ToolResult(call_id=call_id, name=name, content=content),))


# -- estimation -----------------------------------------------------------

def test_estimates_scale_with_length():
    assert estimate_tokens("") == 1
    short = estimate_tokens("hello world")
    long = estimate_tokens("hello world" * 100)
    assert long > short * 50


def test_estimate_counts_tool_calls_and_results():
    plain = Message(role="assistant", content="hi")
    with_call = assistant(tool_calls=(
        ToolCall(id="c1", name="search", arguments={"q": "a long query string"}),))
    assert conversation_tokens([with_call]) > conversation_tokens([plain])


# -- the content store ----------------------------------------------------

def test_store_roundtrips_and_handles_are_unique():
    store = ContentStore()
    a = store.put("first", "read_file")
    b = store.put("second", "read_file")
    assert a != b
    assert store.get(a) == "first"
    assert store.get(b) == "second"
    assert store.get("missing") is None
    assert len(store) == 2


def test_handles_name_their_source():
    store = ContentStore()
    assert store.put("x", "fetch_url").startswith("fetch_url-")


# -- splitting ------------------------------------------------------------

def test_the_goal_and_system_prompt_are_pinned():
    messages = [system("Be helpful."), user("Find the bug."),
                assistant("a"), assistant("b"), assistant("c"), assistant("d"),
                assistant("e"), assistant("f"), assistant("g")]
    pinned, middle, recent = Compactor(keep_recent=2).split(messages)

    assert [m.content for m in pinned] == ["Be helpful.", "Find the bug."]
    assert len(recent) == 2
    assert middle                                   # something to compress


def test_a_later_user_message_is_not_mistaken_for_the_goal():
    messages = [user("the real goal"), assistant("a"), user("a follow-up"),
                assistant("b"), assistant("c"), assistant("d")]
    pinned, _, _ = Compactor(keep_recent=2).split(messages)
    assert [m.content for m in pinned] == ["the real goal"]


def test_a_short_conversation_has_nothing_to_compress():
    messages = [user("goal"), assistant("a")]
    pinned, middle, recent = Compactor(keep_recent=6).split(messages)
    assert middle == []


# -- externalising --------------------------------------------------------

def test_a_large_tool_result_becomes_a_handle():
    compactor = Compactor(keep_recent=1, externalise_above=100)
    big = "x" * 10_000
    messages = [user("goal"), tool_message(big), assistant("done")]

    out, count = compactor.externalise(messages)

    assert count == 1
    content = out[1].tool_results[0].content
    assert "stored as" in content
    assert "search=" in content               # steers the model to search
    assert "cannot be restored in one piece" in content
    assert len(content) < 2_500               # much smaller than the original
    assert len(compactor.store) == 1


def test_externalising_is_lossless():
    compactor = Compactor(keep_recent=1, externalise_above=100)
    original = "important findings " * 500
    messages = [user("goal"), tool_message(original), assistant("done")]

    out, _ = compactor.externalise(messages)

    handle = out[1].tool_results[0].content.split("stored as '")[1].split("'")[0]
    assert compactor.store.get(handle) == original


def test_small_results_are_left_alone():
    compactor = Compactor(keep_recent=1, externalise_above=1000)
    messages = [user("goal"), tool_message("short"), assistant("done")]
    out, count = compactor.externalise(messages)
    assert count == 0
    assert out[1].tool_results[0].content == "short"


def test_recent_results_are_protected_up_to_a_point():
    """The agent is probably still working with them -- but not at any cost."""
    compactor = Compactor(max_tokens=100_000, keep_recent=3, externalise_above=10)
    messages = [user("goal"), tool_message("x" * 5000), assistant("done")]
    out, count = compactor.externalise(messages)
    assert count == 0, "a merely large recent result stays verbatim"


def test_a_recent_result_bigger_than_the_budget_is_still_externalised():
    """Otherwise compaction silently does nothing and the request fails.

    Found by a test: with keep_recent covering the only oversized message,
    a pass reported before == after and the run overflowed anyway.
    """
    compactor = Compactor(max_tokens=400, keep_recent=3, externalise_above=100)
    messages = [user("goal"), tool_message("x" * 50_000), assistant("done")]
    out, count = compactor.externalise(messages)

    assert count == 1
    assert conversation_tokens(out) < conversation_tokens(messages)


# -- the full pass --------------------------------------------------------

async def test_externalising_alone_can_be_enough():
    """No summary call is made if dropping big outputs did the job."""
    compactor = Compactor(max_tokens=500, keep_recent=2, externalise_above=100)
    messages = [system("s"), user("goal"), tool_message("x" * 20_000),
                assistant("a"), assistant("b")]

    called = []

    async def summarise(msgs):
        called.append(msgs)
        return assistant("summary")

    result = await compactor.compact(messages, goal="goal", summarise=summarise)

    assert result.externalised == 1
    assert result.summarised == 0
    assert called == [], "summarising costs a call and was not needed"
    assert result.after < result.before
    assert result.saved > 4_000


async def test_summarising_replaces_the_middle_and_keeps_the_goal():
    compactor = Compactor(max_tokens=100, keep_recent=2, externalise_above=10_000,
                          target_ratio=0.5)
    messages = [system("Be helpful."), user("Find the bug.")]
    messages += [assistant("step " + "x" * 200) for _ in range(10)]

    async def summarise(msgs):
        return assistant("The agent checked ten files and found nothing.")

    result = await compactor.compact(messages, goal="Find the bug.",
                                     summarise=summarise)

    contents = [m.content for m in result.messages]
    assert "Be helpful." in contents
    assert "Find the bug." in contents, "the goal must survive"
    assert any("checked ten files" in c for c in contents)
    assert result.summarised > 0
    assert result.after < result.before


async def test_no_summariser_means_no_summarising():
    compactor = Compactor(max_tokens=50, keep_recent=2, externalise_above=10_000)
    messages = [user("goal")] + [assistant("x" * 500) for _ in range(5)]

    result = await compactor.compact(messages, goal="goal", summarise=None)

    assert result.summarised == 0
    assert len(result.messages) == len(messages)


async def test_an_empty_summary_does_not_delete_history():
    """A failed summary must not silently destroy the run."""
    compactor = Compactor(max_tokens=50, keep_recent=2, externalise_above=10_000)
    messages = [user("goal")] + [assistant("x" * 500) for _ in range(6)]

    async def returns_nothing(msgs):
        return assistant("   ")

    result = await compactor.compact(messages, goal="goal",
                                     summarise=returns_nothing)

    assert result.summarised == 0
    assert len(result.messages) == len(messages)


def test_the_result_reports_what_changed():
    result = CompactionResult(messages=[], before=10_000, after=2_000,
                              externalised=2, summarised=8)
    assert result.saved == 8_000
    assert "10,000" in str(result) and "2,000" in str(result)


# -- the fetch tool -------------------------------------------------------

async def test_fetch_output_returns_a_bounded_page():
    """Returning everything would re-overflow the window it just protected."""
    from dragon.compaction import PAGE_CHARS

    store = ContentStore()
    handle = store.put("x" * 50_000, "read_file")
    t = fetch_tool(store).__dragon_tool__

    page = await t.run({"handle": handle})
    assert len(page) < PAGE_CHARS + 500
    assert "page 1 of" in page
    assert "page=2" in page


async def test_fetch_output_searches_instead_of_paging():
    """A live agent paged blindly through a log and never found the error."""
    store = ContentStore()
    log = "\n".join(f"line {i} ok" for i in range(2000))
    log += "\n2026-12-12 10:47:00 ERROR connection refused"
    handle = store.put(log, "read_file")
    t = fetch_tool(store).__dragon_tool__

    found = await t.run({"handle": handle, "search": "ERROR"})
    assert "connection refused" in found
    assert "10:47" in found
    assert len(found) < 1_000          # one line, not 2,000


async def test_searching_for_something_absent_says_so():
    store = ContentStore()
    handle = store.put("nothing to see\nmove along", "read_file")
    t = fetch_tool(store).__dragon_tool__

    reply = await t.run({"handle": handle, "search": "ERROR"})
    assert "No lines" in reply and "2" in reply


async def test_identical_content_is_stored_once():
    """A fetch-then-compact cycle stored the same file 12 times."""
    store = ContentStore()
    a = store.put("same content", "read_file")
    b = store.put("same content", "read_file")
    assert a == b
    assert len(store) == 1


async def test_fetch_output_rejects_an_unknown_handle():
    t = fetch_tool(ContentStore()).__dragon_tool__
    with pytest.raises(ToolError, match="No stored output"):
        await t.run({"handle": "nope-1234"})


# -- the agent ------------------------------------------------------------

class CountingModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen: list[int] = []

    async def generate(self, messages, tools, output=None):
        self.seen.append(len(messages))
        return self.replies.pop(0) if self.replies else assistant("done")

    async def aclose(self):
        pass


@tool
def big_read(path: str) -> str:
    """Read a file."""
    return "contents " * 5000


async def test_the_agent_compacts_before_it_overflows():
    compactor = Compactor(max_tokens=400, keep_recent=2, externalise_above=100)
    call = ToolCall(id="c1", name="big_read", arguments={"path": "/x"})
    model = CountingModel([
        assistant(tool_calls=(call,)),
        assistant("done"),
    ])
    reports = []

    run = await Agent(
        model=model,
        tools=[big_read],
        compactor=compactor,
        on_compaction=reports.append,
    ).run("read it")

    assert run.output == "done"
    assert reports, "compaction should have been reported"
    assert reports[0].externalised == 1
    assert reports[0].after < reports[0].before


async def test_no_compactor_means_nothing_changes():
    call = ToolCall(id="c1", name="big_read", arguments={"path": "/x"})
    model = CountingModel([assistant(tool_calls=(call,)), assistant("done")])
    run = await Agent(model=model, tools=[big_read]).run("read it")
    assert run.output == "done"


async def test_short_runs_are_untouched():
    compactor = Compactor(max_tokens=100_000)
    reports = []
    await Agent(model=CountingModel([assistant("hi")]), compactor=compactor,
                on_compaction=reports.append).run("hello")
    assert reports == []


# -- the thrash loop ------------------------------------------------------

async def test_fetching_does_not_restart_the_compaction_cycle():
    """The failure this design exists to prevent.

    A live run against sarvam-105b fetched a handle, had the fetched
    content immediately externalised again, fetched the new handle, and
    repeated eight times -- 29,388 tokens for an empty answer, with the
    same three files stored twelve times.

    A bounded page cannot exceed the externalise threshold, so a fetch
    cannot trigger the compaction that removes what it just fetched.
    """
    from dragon.compaction import PAGE_CHARS

    compactor = Compactor(max_tokens=6_000, keep_recent=4,
                          externalise_above=1_500)
    store = compactor.store
    handle = store.put("x" * 60_000, "read_file")

    page = await fetch_tool(store).__dragon_tool__.run({"handle": handle})

    assert estimate_tokens(page) < compactor.externalise_above, (
        "a page must stay under the threshold, or fetching re-triggers "
        "compaction and the agent loops"
    )


async def test_the_placeholder_tells_the_model_not_to_refetch_everything():
    compactor = Compactor(keep_recent=1, externalise_above=100)
    log = "\n".join(f"line {i}" for i in range(2000)) + "\nERROR found here"
    messages = [user("goal"), tool_message(log), assistant("done")]

    out, _ = compactor.externalise(messages)
    placeholder = out[1].tool_results[0].content

    assert "cannot be restored in one piece" in placeholder
    assert "search=" in placeholder
    assert "first lines" in placeholder
    assert "last lines" in placeholder
    # The tail matters: the error was on the last line of a real log.
    assert "ERROR found here" in placeholder


async def test_an_agent_can_find_a_buried_error_after_compaction():
    """End to end: the agent's context is compacted, and it still answers."""
    compactor = Compactor(max_tokens=2_000, keep_recent=2,
                          externalise_above=500)

    log = "\n".join(f"2026-12-12 10:{i:02d}:00 INFO ok" for i in range(900))
    log += "\n2026-12-12 10:47:00 ERROR connection refused: db-primary:5432"

    @tool
    def read_log() -> str:
        """Read the server log."""
        return log

    fetch = fetch_tool(compactor.store)

    class Searches:
        """A model that reads the placeholder and searches rather than pages."""

        def __init__(self):
            self.step = 0

        async def generate(self, messages, tools, output=None):
            self.step += 1
            if self.step == 1:
                return assistant(tool_calls=(
                    ToolCall(id="c1", name="read_log", arguments={}),))
            if self.step == 2:
                # The placeholder told it to search.
                handle = [
                    r.content.split("stored as '")[1].split("'")[0]
                    for m in messages for r in m.tool_results
                    if "stored as '" in r.content
                ][0]
                return assistant(tool_calls=(ToolCall(
                    id="c2", name="fetch_output",
                    arguments={"handle": handle, "search": "ERROR"}),))
            return assistant("The error is 'connection refused: db-primary:5432' "
                             "at 10:47:00.")

        async def aclose(self):
            pass

    reports = []
    run = await Agent(
        model=Searches(),
        tools=[read_log, fetch],
        compactor=compactor,
        on_compaction=reports.append,
        max_steps=6,
    ).run("What error is in the log and when?")

    assert "connection refused" in run.output
    assert "10:47" in run.output
    assert reports, "the log was large enough to force compaction"
    assert len(run.steps) <= 4, "it must not thrash"
