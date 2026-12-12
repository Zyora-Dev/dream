import pytest

from dragon.agent import Agent
from dragon.approval import (
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalRequired,
    _request_id,
)
from dragon.hooks import Suspend
from dragon.messages import ToolCall, assistant
from dragon.store import FileStore, MemoryStore
from dragon.tools import tool

charged: list[tuple[str, float]] = []
emailed: list[str] = []


@tool
def charge_card(customer: str, amount: float) -> str:
    """Charge a customer's card."""
    charged.append((customer, amount))
    return f"charged {customer} {amount}"


@tool
def send_email(to: str) -> str:
    """Send an email."""
    emailed.append(to)
    return f"sent to {to}"


@tool
def lookup(name: str) -> str:
    """Look something up. Harmless."""
    return f"found {name}"


class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)

    async def generate(self, messages, tools, output=None):
        return self.replies.pop(0) if self.replies else assistant("done")

    async def aclose(self):
        pass


def call_charge(call_id="c1", amount=2500.0):
    return ToolCall(id=call_id, name="charge_card",
                    arguments={"customer": "Priya", "amount": amount})


def setup_function():
    charged.clear()
    emailed.clear()


@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path):
    return MemoryStore() if request.param == "memory" else FileStore(tmp_path)


# -- request identity -----------------------------------------------------

def test_the_same_action_gets_the_same_id_despite_a_new_call_id():
    """Models generate a fresh call id every turn.

    Keying on the call id meant a resumed run asked again, skipped the
    approved charge, and then told the user it had charged the card.
    """
    a = _request_id("r1", call_charge("c1"))
    b = _request_id("r1", call_charge("c99"))
    assert a == b


def test_different_arguments_get_different_ids():
    """An approval for 2,500 must not authorise 25,000."""
    assert _request_id("r1", call_charge(amount=2500.0)) != \
           _request_id("r1", call_charge(amount=25000.0))


def test_different_runs_do_not_share_approvals():
    assert _request_id("r1", call_charge()) != _request_id("r2", call_charge())


# -- when approval is required --------------------------------------------

def test_named_tools_require_approval():
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    assert policy.needs_approval(call_charge())[0]
    assert not policy.needs_approval(
        ToolCall(id="c1", name="lookup", arguments={"name": "x"}))[0]


def test_a_conditional_rule_can_escalate_by_value():
    policy = ApprovalPolicy(when=lambda c: c.arguments.get("amount", 0) > 1000)
    assert policy.needs_approval(call_charge(amount=5000.0))[0]
    assert not policy.needs_approval(call_charge(amount=10.0))[0]


def test_untrusted_reads_can_require_approval():
    from dragon.taint import Origin, clear_turn, mark_turn

    policy = ApprovalPolicy(after_untrusted_read=True)
    clear_turn()
    assert not policy.needs_approval(call_charge())[0]

    mark_turn([Origin(source="tool:read_email")])
    required, reason = policy.needs_approval(call_charge())
    assert required
    assert "read_email" in reason
    clear_turn()


# -- suspending and resuming ----------------------------------------------

async def test_a_run_parks_instead_of_charging(store):
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])

    run = await agent.run("charge Priya", run_id="r1", store=store)

    assert run.awaiting_approval
    assert charged == [], "nothing may happen before a person decides"
    assert run.pending.tool == "charge_card"
    assert run.pending.arguments["amount"] == 2500.0


async def test_the_request_shows_a_person_what_they_are_approving():
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("refund the duplicate payment", run_id="r1",
                          store=MemoryStore())

    described = run.pending.describe()
    assert "charge_card" in described
    assert "2500.0" in described
    assert "Priya" in described
    # The goal matters: "charge 2500" reads differently under "refund the
    # duplicate payment".
    assert "refund the duplicate payment" in described
    assert "always requires approval" in described


async def test_approving_lets_the_resumed_run_act(store):
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge("c1"),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge Priya", run_id="r1", store=store)

    await policy.approve(run.pending.id, store, by="priya@example.com")

    # A real model issues a new call id on the next turn.
    resumed = Agent(
        model=FakeModel([assistant(tool_calls=(call_charge("c99"),)),
                         assistant("Charged.")]),
        tools=[charge_card], middleware=[policy],
    )
    final = await resumed.resume("r1", store)

    assert charged == [("Priya", 2500.0)]
    assert final.output == "Charged."
    assert not final.awaiting_approval


async def test_denying_tells_the_model_not_to_retry(store):
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge Priya", run_id="r1", store=store)

    await policy.deny(run.pending.id, store, by="finance",
                      reason="the invoice is disputed")

    resumed = Agent(
        model=FakeModel([assistant(tool_calls=(call_charge("c99"),)),
                         assistant("It was refused.")]),
        tools=[charge_card], middleware=[policy],
    )
    final = await resumed.resume("r1", store)

    assert charged == []
    denial = [r for s in final.steps for r in s.results if not r.ok][0]
    assert "finance" in denial.content
    assert "disputed" in denial.content
    assert "Do not try it again" in denial.content


async def test_an_approval_does_not_authorise_a_different_amount(store):
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(amount=100.0),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge Priya", run_id="r1", store=store)
    await policy.approve(run.pending.id, store, by="priya")

    # The model comes back asking for ten times as much.
    resumed = Agent(
        model=FakeModel([assistant(tool_calls=(call_charge(amount=1000.0),))]),
        tools=[charge_card], middleware=[policy],
    )
    final = await resumed.resume("r1", store)

    # The approved 100 runs on resume; the 1,000 does not inherit consent.
    assert charged == [("Priya", 100.0)]
    assert final.awaiting_approval, "the larger charge needs its own approval"
    assert final.pending.arguments["amount"] == 1000.0


async def test_the_decision_survives_a_crash(store):
    """A person may approve, then the process dies before acting."""
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge Priya", run_id="r1", store=store)
    await policy.approve(run.pending.id, store, by="priya@example.com")

    # A completely fresh policy, as a restarted process would have.
    fresh = ApprovalPolicy(requires_approval={"charge_card"})
    loaded = await fresh.load_decisions("r1", store)
    assert loaded == 1

    resumed = Agent(
        model=FakeModel([assistant(tool_calls=(call_charge("c99"),)),
                         assistant("Charged.")]),
        tools=[charge_card], middleware=[fresh],
    )
    await resumed.resume("r1", store)
    assert charged == [("Priya", 2500.0)]


async def test_tools_that_need_no_approval_are_untouched(store):
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    call = ToolCall(id="c1", name="lookup", arguments={"name": "Priya"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call,)),
                                   assistant("found her")]),
                  tools=[lookup, charge_card], middleware=[policy])

    run = await agent.run("look up Priya", run_id="r1", store=store)
    assert not run.awaiting_approval
    assert run.output == "found her"


async def test_approval_is_not_swallowed_by_pipeline_error_handling():
    """The pipeline steps over a broken middleware; it must not step over this.

    A first version did, and the card was charged without approval.
    """
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    assert issubclass(ApprovalRequired, Suspend)

    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge", run_id="r1", store=MemoryStore())

    assert run.awaiting_approval
    assert charged == []


def test_the_exception_says_how_to_continue():
    request = ApprovalRequest(id="r1-charge_card-abc", run_id="r1",
                              tool="charge_card", arguments={"amount": 10},
                              step=0)
    message = str(ApprovalRequired(request))
    assert "policy.approve" in message
    assert "policy.deny" in message
    assert "agent.resume" in message
    assert "r1" in message


# -- the live failure -----------------------------------------------------

async def test_an_approved_call_runs_even_if_the_model_never_asks_again(store):
    """The bug a live run found, and the reason replay exists.

    sarvam-105b parked for approval, was approved, and on resume saw its
    own earlier request sitting in the history. It concluded the refund had
    gone through and told the user so. The ledger was empty.

    Resume must not depend on the model choosing to ask a second time.
    """
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("refund Priya", run_id="r1", store=store)
    await policy.approve(run.pending.id, store, by="priya")

    # The model does NOT re-request. It just narrates.
    resumed = Agent(
        model=FakeModel([assistant("Done, I refunded her card.")]),
        tools=[charge_card], middleware=[policy],
    )
    final = await resumed.resume("r1", store)

    assert charged == [("Priya", 2500.0)], (
        "the approved call must run, whatever the model does next"
    )
    assert final.output


async def test_a_parked_call_is_answered_so_the_model_knows_it_did_not_run(store):
    """A dangling tool call reads to a model as a success."""
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("refund Priya", run_id="r1", store=store)

    snapshot = await store.load("r1")
    results = [r for m in snapshot.messages for r in m.tool_results]
    assert results, "the parked call must be answered"
    assert "NOT RUN" in results[0].content
    assert "Nothing has happened yet" in results[0].content
    assert results[0].ok is False


async def test_a_replayed_call_does_not_run_twice(store):
    """Replay plus a model that also re-requests must not double-charge."""
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge", run_id="r1", store=store)
    await policy.approve(run.pending.id, store, by="priya")

    resumed = Agent(
        model=FakeModel([assistant(tool_calls=(call_charge("c99"),)),
                         assistant("Charged.")]),
        tools=[charge_card], middleware=[policy],
    )
    await resumed.resume("r1", store)

    assert charged == [("Priya", 2500.0)], "exactly once, not twice"


async def test_resuming_without_a_decision_does_not_abandon_the_request(store):
    """A run must not quietly finish while someone is still being asked.

    Found by a CLI test: resuming an unapproved run let the model see the
    NOT RUN result, give up, answer, and the run was marked finished. The
    pending request was silently lost.
    """
    policy = ApprovalPolicy(requires_approval={"charge_card"})
    agent = Agent(model=FakeModel([assistant(tool_calls=(call_charge(),))]),
                  tools=[charge_card], middleware=[policy])
    run = await agent.run("charge Priya", run_id="r1", store=store)
    assert run.awaiting_approval

    # Nobody has decided yet.
    resumed = Agent(model=FakeModel([assistant("Done.")]),
                    tools=[charge_card], middleware=[policy])
    again = await resumed.resume("r1", store)

    assert again.awaiting_approval, "the request is still outstanding"
    assert again.output == "", "it must not answer as though it had finished"
    assert charged == []

    snapshot = await store.load("r1")
    assert snapshot.status != "finished"
