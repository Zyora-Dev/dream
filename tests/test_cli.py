import json
import sys

import pytest

from dragon.cli import build_parser, load_agent, main


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project on disk with an agent the CLI can import."""
    (tmp_path / "myagent.py").write_text(
        '''
from dragon import Agent, ApprovalPolicy, tool
from dragon.messages import ToolCall, assistant

ledger = []

@tool
def charge_card(customer: str, amount: float) -> str:
    """Charge a card."""
    ledger.append(amount)
    return f"charged {amount}"

class Scripted:
    def __init__(self):
        self.replies = [
            assistant(tool_calls=(ToolCall(id="c1", name="charge_card",
                arguments={"customer": "Priya", "amount": 2500.0}),)),
            assistant("Done."),
        ]
    async def generate(self, m, t, output=None):
        return self.replies.pop(0) if self.replies else assistant("done")
    async def aclose(self):
        pass

policy = ApprovalPolicy(requires_approval={"charge_card"})
billing = Agent(model=Scripted(), tools=[charge_card], middleware=[policy])

def make_billing():
    return Agent(model=Scripted(), tools=[charge_card], middleware=[policy])
'''
    )
    monkeypatch.chdir(tmp_path)
    sys.path.insert(0, str(tmp_path))
    yield tmp_path
    sys.path.remove(str(tmp_path))
    sys.modules.pop("myagent", None)


def run_cli(*argv, store=None):
    args = list(argv)
    if store is not None:
        args = ["--store", str(store), *args]
    return main(args)


# -- argument parsing -----------------------------------------------------

def test_every_command_is_registered():
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "command"]
    assert actions
    registered = set(actions[0].choices)
    assert registered == {"runs", "show", "pending", "approve", "deny",
                          "resume", "run", "chat", "doctor"}


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "command" in capsys.readouterr().out


def test_version_is_reported(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "dragon" in capsys.readouterr().out


# -- loading an agent -----------------------------------------------------

def test_an_agent_is_loaded_from_module_and_attribute(project):
    agent = load_agent("myagent:billing")
    assert hasattr(agent, "run")


def test_a_factory_is_called(project):
    """A project that builds its agent from config returns a callable."""
    agent = load_agent("myagent:make_billing")
    assert hasattr(agent, "run")


def test_a_malformed_app_says_what_it_wanted(project, capsys):
    with pytest.raises(SystemExit):
        load_agent("myagent")
    assert "module:attribute" in capsys.readouterr().err


def test_an_unknown_module_is_reported(project, capsys):
    with pytest.raises(SystemExit):
        load_agent("nosuchmodule:thing")
    assert "could not import" in capsys.readouterr().err


def test_a_missing_attribute_lists_what_exists(project, capsys):
    with pytest.raises(SystemExit):
        load_agent("myagent:nosuchthing")
    error = capsys.readouterr().err
    assert "no attribute" in error
    assert "billing" in error, "it should say what the module does define"


# -- the approval cycle, from the command line ----------------------------

def test_the_full_cycle(project, capsys):
    store = project / ".dragon"

    assert run_cli("run", "refund Priya", "--app", "myagent:billing",
                   "--run-id", "r1", store=store) == 2
    parked = capsys.readouterr().out
    assert "waiting for approval" in parked
    assert "charge_card" in parked
    assert "dragon approve" in parked, "it must say how to continue"

    import myagent
    assert myagent.ledger == [], "nothing may happen before approval"

    assert run_cli("pending", store=store) == 0
    pending = capsys.readouterr().out
    assert "charge_card" in pending
    request_id = [line for line in pending.splitlines()
                  if line.startswith("r1-")][0].strip()

    assert run_cli("approve", request_id, "--by", "priya@example.com",
                   store=store) == 0
    assert "approved" in capsys.readouterr().out

    assert run_cli("resume", "r1", "--app", "myagent:billing", store=store) == 0
    assert "Done." in capsys.readouterr().out
    assert myagent.ledger == [2500.0], "the approved charge must have run"

    assert run_cli("runs", store=store) == 0
    assert "finished" in capsys.readouterr().out


def test_denying_stops_the_charge(project, capsys):
    store = project / ".dragon"
    run_cli("run", "refund", "--app", "myagent:billing", "--run-id", "r1",
            store=store)
    capsys.readouterr()

    run_cli("pending", store=store)
    request_id = [line for line in capsys.readouterr().out.splitlines()
                  if line.startswith("r1-")][0].strip()

    assert run_cli("deny", request_id, "--by", "finance",
                   "--reason", "disputed", store=store) == 0
    assert "denied" in capsys.readouterr().out

    run_cli("resume", "r1", "--app", "myagent:billing", store=store)
    import myagent
    assert myagent.ledger == []


def test_a_parked_request_is_visible_to_another_process(project, capsys):
    """`dragon pending` found nothing until the request was persisted.

    The decision was stored, but the request was not, so nothing outside
    the process that parked could see what needed approving.
    """
    store = project / ".dragon"
    run_cli("run", "refund", "--app", "myagent:billing", "--run-id", "r1",
            store=store)
    capsys.readouterr()

    # A fresh invocation, as a reviewer on another machine would run.
    assert run_cli("pending", "--json", store=store) == 0
    found = json.loads(capsys.readouterr().out)
    assert len(found) == 1
    assert found[0]["tool"] == "charge_card"
    assert found[0]["arguments"]["amount"] == 2500.0


# -- inspection -----------------------------------------------------------

def test_runs_reports_nothing_when_empty(project, capsys):
    assert run_cli("runs", store=project / "empty") == 0
    assert "no runs" in capsys.readouterr().out


def test_show_prints_the_conversation(project, capsys):
    store = project / ".dragon"
    run_cli("run", "refund Priya", "--app", "myagent:billing", "--run-id", "r1",
            store=store)
    capsys.readouterr()

    assert run_cli("show", "r1", store=store) == 0
    shown = capsys.readouterr().out
    assert "refund Priya" in shown
    assert "charge_card" in shown
    assert "NOT RUN" in shown


def test_show_json_is_parseable(project, capsys):
    store = project / ".dragon"
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "r1", store=store)
    capsys.readouterr()

    run_cli("show", "r1", "--json", store=store)
    data = json.loads(capsys.readouterr().out)
    assert data["run_id"] == "r1"
    assert data["messages"]


def test_an_unknown_run_lists_what_exists(project, capsys):
    store = project / ".dragon"
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "real",
            store=store)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_cli("show", "ghost", store=store)
    assert "real" in capsys.readouterr().err


def test_approving_a_typo_is_refused(project, capsys):
    """A silent success would record a decision that applies to nothing."""
    store = project / ".dragon"
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "r1", store=store)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_cli("approve", "r1-charge_card-wrongdigest", "--by", "me",
                store=store)
    assert "no request" in capsys.readouterr().err


# -- doctor ---------------------------------------------------------------

def test_doctor_reports_a_missing_key(project, capsys, monkeypatch):
    for variable in ("SARVAM_API_KEY", "FIREWORKS_API_KEY",
                     "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(variable, raising=False)

    assert run_cli("doctor", store=project / ".dragon") == 1
    assert "no API key is set" in capsys.readouterr().out


def test_doctor_passes_when_a_key_is_present(project, capsys, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    assert run_cli("doctor", store=project / ".dragon") == 0
    output = capsys.readouterr().out
    assert "pydantic" in output
    assert "test-key" not in output, "a key must never be printed"


# -- chat -----------------------------------------------------------------

def test_chat_refuses_an_unknown_provider(project, capsys):
    with pytest.raises(SystemExit):
        run_cli("chat", "--provider", "nosuchprovider",
                store=project / ".dragon")
    error = capsys.readouterr().err
    assert "unknown provider" in error
    assert "sarvam" in error, "it should say what is available"


def test_chat_says_which_variable_to_set(project, capsys, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        run_cli("chat", "--provider", "sarvam", store=project / ".dragon")
    error = capsys.readouterr().err
    assert "SARVAM_API_KEY is not set" in error
    assert "export SARVAM_API_KEY" in error


def test_chat_exits_cleanly_on_eof(project, capsys, monkeypatch):
    """Ctrl-D must leave the terminal, not a traceback."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError))

    assert run_cli("chat", store=project / ".dragon") == 0


def test_chat_survives_a_failing_model(project, capsys, monkeypatch):
    """A REPL that dies on the first bad request is useless."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    prompts = iter(["hello", EOFError])

    def fake_input(_):
        value = next(prompts)
        if value is EOFError:
            raise EOFError
        return value

    monkeypatch.setattr("builtins.input", fake_input)

    async def explode(self, messages, tools, output=None):
        raise RuntimeError("provider is down")

    monkeypatch.setattr("dragon.adapters.OpenAICompatible.generate", explode)

    assert run_cli("chat", store=project / ".dragon") == 0
    assert "provider is down" in capsys.readouterr().out


# -- misc -----------------------------------------------------------------

def test_runs_json_is_parseable(project, capsys):
    store = project / ".dragon"
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "r1", store=store)
    capsys.readouterr()

    run_cli("runs", "--json", store=store)
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["run_id"] == "r1"
    assert rows[0]["awaiting_approval"] is True


def test_pending_reports_nothing_when_empty(project, capsys):
    assert run_cli("pending", store=project / "empty") == 0
    assert "nothing is waiting" in capsys.readouterr().out


def test_show_full_does_not_truncate(project, capsys):
    store = project / ".dragon"
    run_cli("run", "x" * 500, "--app", "myagent:billing", "--run-id", "r1",
            store=store)
    capsys.readouterr()

    run_cli("show", "r1", "--full", store=store)
    assert "x" * 400 in capsys.readouterr().out


def test_resume_reports_a_still_pending_run(project, capsys):
    store = project / ".dragon"
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "r1", store=store)
    capsys.readouterr()

    # Resuming without approving leaves it waiting.
    assert run_cli("resume", "r1", "--app", "myagent:billing", store=store) == 2
    assert "still waiting" in capsys.readouterr().out


def test_deny_for_an_unknown_run_is_refused(project, capsys):
    with pytest.raises(SystemExit):
        run_cli("deny", "ghost-tool-abc123", "--by", "me",
                store=project / ".dragon")
    assert "no run" in capsys.readouterr().err


def test_the_store_can_be_set_by_environment(project, capsys, monkeypatch):
    monkeypatch.setenv("DRAGON_STORE", str(project / "custom"))
    run_cli("run", "x", "--app", "myagent:billing", "--run-id", "r1")
    capsys.readouterr()
    assert (project / "custom").exists()
