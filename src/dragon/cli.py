"""The dragon command.

A framework whose runs survive a crash needs a way to look at them from
outside the process that made them. That is most of what this does:

    dragon runs                     what is stored, and what state it is in
    dragon show <run-id>            every step, tool call and result
    dragon pending                  what is waiting on a person
    dragon approve <id> --by me     record a decision
    dragon resume <run-id> -m ...   carry on

Plus `dragon chat` for trying a model without writing a script, and
`dragon doctor` for working out why nothing runs.

The run commands need a module that builds your agent, because dragon
cannot know your tools:

    dragon resume r1 --app myproject.agents:billing
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__

DEFAULT_STORE = "./.dragon"


# -- output ---------------------------------------------------------------

def _colour(enabled: bool) -> dict[str, str]:
    if not enabled:
        return dict.fromkeys(
            ["dim", "bold", "red", "green", "yellow", "blue", "reset"], ""
        )
    return {
        "dim": "\033[90m", "bold": "\033[1m", "red": "\033[31m",
        "green": "\033[32m", "yellow": "\033[33m", "blue": "\033[34m",
        "reset": "\033[0m",
    }


C = _colour(sys.stdout.isatty() and os.environ.get("NO_COLOR") is None)


def fail(message: str, hint: str = "") -> None:
    print(f"{C['red']}error{C['reset']} {message}", file=sys.stderr)
    if hint:
        print(f"  {hint}", file=sys.stderr)
    raise SystemExit(1)


def _age(seconds: float) -> str:
    import time

    delta = time.time() - seconds
    for limit, unit, name in ((60, 1, "s"), (3600, 60, "m"),
                              (86400, 3600, "h"), (float("inf"), 86400, "d")):
        if delta < limit:
            return f"{int(delta / unit)}{name} ago"
    return "a while ago"


# -- loading the user's agent ---------------------------------------------

def load_agent(spec: str) -> Any:
    """Import "module:attribute" and return the Agent it names.

    Accepts an Agent or a callable returning one, so a factory that reads
    configuration works as well as a module-level instance.
    """
    if ":" not in spec:
        fail(
            f"{spec!r} is not a valid --app",
            'use "module:attribute", e.g. --app myproject.agents:billing',
        )
    module_name, _, attribute = spec.partition(":")

    # The agent usually lives in the project being worked on.
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))

    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        fail(f"could not import {module_name!r}: {e}",
             "is it on the path? try running from the project root")
    try:
        found = getattr(module, attribute)
    except AttributeError:
        # Suggest agents, not every import in the file. A first version
        # listed "Agent, tool, ToolCall" and truncated the actual agent off
        # the end of the line.
        agents = [
            name for name, value in vars(module).items()
            if not name.startswith("_") and hasattr(value, "run")
            and hasattr(value, "resume")
        ]
        if agents:
            hint = f"it defines these agents: {', '.join(agents)}"
        else:
            public = [n for n in vars(module) if not n.startswith("_")]
            hint = (f"it defines no Agent. Public names: "
                    f"{', '.join(public[:8]) or 'none'}")
        fail(f"{module_name!r} has no attribute {attribute!r}", hint)

    return found() if callable(found) and not hasattr(found, "run") else found


def open_store(path: str) -> Any:
    from .store import FileStore

    return FileStore(path)


# -- commands -------------------------------------------------------------

async def cmd_runs(args: argparse.Namespace) -> int:
    store = open_store(args.store)
    ids = await store.list_runs()
    if not ids:
        print(f"no runs in {args.store}")
        return 0

    rows = []
    for run_id in ids:
        snapshot = await store.load(run_id)
        if snapshot is None:
            continue
        pending = snapshot.extra.get("requests", {})
        decided = snapshot.extra.get("approvals", {})
        waiting = len(pending) > len(decided)
        rows.append((run_id, snapshot.status, len(snapshot.messages),
                     snapshot.step, _age(snapshot.updated_at), waiting))

    if args.json:
        print(json.dumps([
            {"run_id": r[0], "status": r[1], "messages": r[2], "step": r[3],
             "awaiting_approval": r[5]} for r in rows
        ], indent=2))
        return 0

    width = max(len(r[0]) for r in rows)
    print(f"{'RUN':<{width}}  {'STATUS':<10} {'STEP':>4} {'MSGS':>5}  UPDATED")
    for run_id, status, messages, step, age, waiting in rows:
        shown = "awaiting approval" if waiting else status
        tint = (C["yellow"] if waiting else
                C["green"] if status == "finished" else C["blue"])
        print(f"{run_id:<{width}}  {tint}{shown:<10}{C['reset']} "
              f"{step:>4} {messages:>5}  {C['dim']}{age}{C['reset']}")
    return 0


async def cmd_show(args: argparse.Namespace) -> int:
    store = open_store(args.store)
    snapshot = await store.load(args.run_id)
    if snapshot is None:
        known = await store.list_runs()
        fail(f"no run named {args.run_id!r}",
             f"known runs: {', '.join(known) if known else 'none'}")

    if args.json:
        print(json.dumps(snapshot.to_json(), indent=2, default=str))
        return 0

    print(f"{C['bold']}{snapshot.run_id}{C['reset']}  "
          f"{snapshot.status}  step {snapshot.step}")
    if snapshot.goal:
        print(f"{C['dim']}goal:{C['reset']} {snapshot.goal}")
    if snapshot.taint_sources:
        sources = ", ".join(t["source"] for t in snapshot.taint_sources)
        print(f"{C['yellow']}untrusted content read from: {sources}{C['reset']}")
    print()

    limit = (args.full and 10_000) or 300
    for message in snapshot.messages:
        if message.role == "system":
            print(f"{C['dim']}system  {message.content[:limit]}{C['reset']}")
        elif message.role == "user":
            print(f"{C['bold']}user{C['reset']}    {message.content[:limit]}")
        elif message.role == "assistant":
            if message.content:
                print(f"model   {message.content[:limit]}")
            for call in message.tool_calls:
                print(f"{C['blue']}  -> {call.name}({call.arguments}){C['reset']}")
        for result in message.tool_results:
            tint = C["green"] if result.ok else C["red"]
            mark = "ok" if result.ok else "failed"
            body = result.content[:limit].replace("\n", " ")
            print(f"{tint}  <- {mark}{C['reset']} {body}")
    return 0


async def cmd_pending(args: argparse.Namespace) -> int:
    from .approval import ApprovalRequest

    store = open_store(args.store)
    found = []
    for run_id in await store.list_runs():
        snapshot = await store.load(run_id)
        if snapshot is None:
            continue
        decided = snapshot.extra.get("approvals", {})
        for request_id, data in snapshot.extra.get("requests", {}).items():
            if request_id not in decided:
                found.append(ApprovalRequest.from_json(data))

    if not found:
        print("nothing is waiting for approval")
        return 0

    if args.json:
        print(json.dumps([r.to_json() for r in found], indent=2))
        return 0

    for request in found:
        print(f"{C['yellow']}{request.id}{C['reset']}")
        print(request.describe())
        print(f"  {C['dim']}dragon approve {request.id} --by you{C['reset']}")
        print()
    return 0


async def _decide(args: argparse.Namespace, approved: bool) -> int:
    from .approval import ApprovalPolicy

    store = open_store(args.store)
    policy = ApprovalPolicy()

    # The request must exist, or a typo silently records a decision that
    # never applies to anything.
    run_id = args.request_id.rsplit("-", 2)[0]
    snapshot = await store.load(run_id)
    if snapshot is None:
        fail(f"no run {run_id!r} for request {args.request_id!r}",
             "run `dragon pending` to see what is waiting")
    if args.request_id not in snapshot.extra.get("requests", {}):
        waiting = list(snapshot.extra.get("requests", {}))
        fail(f"run {run_id!r} has no request {args.request_id!r}",
             f"it has: {', '.join(waiting) if waiting else 'none'}")

    from .approval import ApprovalRequest
    policy._requests[args.request_id] = ApprovalRequest.from_json(
        snapshot.extra["requests"][args.request_id]
    )
    policy._pending[args.request_id] = policy._requests[args.request_id]

    if approved:
        await policy.approve(args.request_id, store, by=args.by, reason=args.reason)
        print(f"{C['green']}approved{C['reset']} {args.request_id}")
    else:
        await policy.deny(args.request_id, store, by=args.by, reason=args.reason)
        print(f"{C['red']}denied{C['reset']} {args.request_id}")
    print(f"  {C['dim']}dragon resume {run_id} --app ...{C['reset']}")
    return 0


async def cmd_approve(args: argparse.Namespace) -> int:
    return await _decide(args, approved=True)


async def cmd_deny(args: argparse.Namespace) -> int:
    return await _decide(args, approved=False)


async def cmd_resume(args: argparse.Namespace) -> int:
    agent = load_agent(args.app)
    store = open_store(args.store)
    run = await agent.resume(args.run_id, store)

    if run.awaiting_approval:
        print(f"{C['yellow']}still waiting for approval{C['reset']}")
        print(run.pending.describe())
        return 2
    print(run.output)
    return 0


async def cmd_run(args: argparse.Namespace) -> int:
    agent = load_agent(args.app)
    store = open_store(args.store) if args.run_id else None
    run = await agent.run(args.prompt, run_id=args.run_id, store=store)

    if run.awaiting_approval:
        print(f"{C['yellow']}waiting for approval{C['reset']}")
        print(run.pending.describe())
        print(f"\n  {C['dim']}dragon approve {run.pending.id} --by you{C['reset']}")
        return 2
    print(run.output)
    if run.usage.tokens:
        print(f"\n{C['dim']}{run.usage}{C['reset']}", file=sys.stderr)
    return 0


async def cmd_chat(args: argparse.Namespace) -> int:
    """Talk to a model, to check a key and a model id work."""
    from .adapters import fireworks, sarvam
    from .agent import Agent

    builders = {"sarvam": sarvam, "fireworks": fireworks}
    if args.provider not in builders:
        fail(f"unknown provider {args.provider!r}",
             f"choose one of: {', '.join(builders)}")

    model = builders[args.provider](args.model)
    if not model.api_key:
        variable = f"{args.provider.upper()}_API_KEY"
        fail(f"{variable} is not set",
             f"export {variable}=... and try again")

    agent = Agent(model=model)
    print(f"{C['dim']}{args.provider}: {args.model}  (ctrl-d to exit){C['reset']}")

    convo = None
    from .messages import Conversation

    convo = Conversation()
    while True:
        try:
            prompt = input(f"{C['bold']}> {C['reset']}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        try:
            run = await agent.run(prompt, conversation=convo)
        except Exception as e:
            print(f"{C['red']}{type(e).__name__}{C['reset']} {e}")
            continue
        print(run.output)
        convo = run.conversation
    await model.aclose()
    return 0


async def cmd_doctor(args: argparse.Namespace) -> int:
    """Why is nothing working?"""
    ok = True

    print(f"{C['bold']}dragon {__version__}{C['reset']}")
    print(f"python {sys.version.split()[0]}")

    # A system Python here usually means the install fought PEP 668.
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        print(f"{C['dim']}running in a virtual environment{C['reset']}")
    else:
        print(f"{C['yellow']}not in a virtual environment{C['reset']} -- "
              "fine for `uv tool install`, otherwise prefer `uv venv`")
    print()

    for package in ("pydantic", "httpx"):
        try:
            module = importlib.import_module(package)
            print(f"  {C['green']}ok{C['reset']}      {package} "
                  f"{getattr(module, '__version__', '')}")
        except ImportError:
            print(f"  {C['red']}missing{C['reset']} {package}")
            ok = False

    print()
    for variable in ("SARVAM_API_KEY", "FIREWORKS_API_KEY", "ANTHROPIC_API_KEY",
                     "OPENAI_API_KEY"):
        value = os.environ.get(variable)
        state = (f"{C['green']}set{C['reset']}" if value
                 else f"{C['dim']}not set{C['reset']}")
        print(f"  {state:<20} {variable}")

    print()
    path = Path(args.store)
    if path.exists():
        count = len(list(path.glob("*.json")))
        print(f"  {C['green']}ok{C['reset']}      store {args.store} "
              f"({count} run{'s' if count != 1 else ''})")
    else:
        print(f"  {C['dim']}none{C['reset']}    store {args.store} "
              "does not exist yet")

    if not any(os.environ.get(v) for v in
               ("SARVAM_API_KEY", "FIREWORKS_API_KEY", "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY")):
        print(f"\n  {C['yellow']}no API key is set{C['reset']} -- "
              "export one, e.g. SARVAM_API_KEY")
        ok = False

    return 0 if ok else 1


# -- wiring ---------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dragon",
        description="Inspect, resume and approve dragon agent runs.",
    )
    parser.add_argument("--version", action="version",
                        version=f"dragon {__version__}")
    parser.add_argument("--store", default=os.environ.get("DRAGON_STORE",
                                                          DEFAULT_STORE),
                        help=f"where runs are stored (default {DEFAULT_STORE})")

    sub = parser.add_subparsers(dest="command", metavar="command")

    runs = sub.add_parser("runs", help="list stored runs")
    runs.add_argument("--json", action="store_true")
    runs.set_defaults(handler=cmd_runs)

    show = sub.add_parser("show", help="show one run in full")
    show.add_argument("run_id")
    show.add_argument("--full", action="store_true", help="do not truncate")
    show.add_argument("--json", action="store_true")
    show.set_defaults(handler=cmd_show)

    pending = sub.add_parser("pending", help="what is waiting for a person")
    pending.add_argument("--json", action="store_true")
    pending.set_defaults(handler=cmd_pending)

    approve = sub.add_parser("approve", help="approve a pending request")
    approve.add_argument("request_id")
    approve.add_argument("--by", default=os.environ.get("USER", ""),
                         help="who is approving (recorded)")
    approve.add_argument("--reason", default="")
    approve.set_defaults(handler=cmd_approve)

    deny = sub.add_parser("deny", help="deny a pending request")
    deny.add_argument("request_id")
    deny.add_argument("--by", default=os.environ.get("USER", ""))
    deny.add_argument("--reason", default="")
    deny.set_defaults(handler=cmd_deny)

    resume = sub.add_parser("resume", help="continue an interrupted run")
    resume.add_argument("run_id")
    resume.add_argument("--app", required=True,
                        help='module:attribute naming your Agent')
    resume.set_defaults(handler=cmd_resume)

    run = sub.add_parser("run", help="start a run")
    run.add_argument("prompt")
    run.add_argument("--app", required=True,
                     help='module:attribute naming your Agent')
    run.add_argument("--run-id", default=None,
                     help="store the run under this id so it can be resumed")
    run.set_defaults(handler=cmd_run)

    chat = sub.add_parser("chat", help="talk to a model, to check it works")
    chat.add_argument("--provider", default="sarvam")
    chat.add_argument("--model", default="sarvam-105b")
    chat.set_defaults(handler=cmd_chat)

    doctor = sub.add_parser("doctor", help="check the setup")
    doctor.set_defaults(handler=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "handler", None):
        parser.print_help()
        return 0

    try:
        return asyncio.run(args.handler(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
