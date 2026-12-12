"""Kill the process mid-run, then resume without repeating work.

    set -a && source .env && set +a
    python examples/resume_demo.py sarvam          # crashes on purpose
    python examples/resume_demo.py sarvam resume   # picks up where it died

The tool records a file every time it runs, so you can see for yourself
that resuming does not call it twice.
"""

import asyncio
import os
import sys
from pathlib import Path

from dragon import Agent, FileStore, fireworks, sarvam, tool

RUNS = Path("./.demo_runs")
LEDGER = RUNS / "ledger.txt"
RUN_ID = "invoice-4471"


@tool
def charge_card(customer: str, amount: float) -> str:
    """Charge a customer's card. This cannot be undone."""
    RUNS.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(f"CHARGED {customer} {amount}\n")
    return f"charged {customer} {amount}"


@tool
def lookup_customer(name: str) -> str:
    """Look up a customer's account."""
    return f"{name}: account active, balance 0.00, card ending 4242"


def build(which: str) -> Agent:
    if which == "sarvam":
        model = sarvam(os.environ.get("SARVAM_MODEL", "sarvam-105b"))
    else:
        model = fireworks(os.environ.get(
            "FIREWORKS_MODEL", "accounts/fireworks/models/kimi-k2-instruct-0905"))
    return Agent(
        model=model,
        tools=[lookup_customer, charge_card],
        instructions="You are a billing assistant. Act without asking.",
    )


async def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "sarvam"
    resuming = len(sys.argv) > 2 and sys.argv[2] == "resume"

    if which == "sarvam" and not os.environ.get("SARVAM_API_KEY"):
        sys.exit("SARVAM_API_KEY is not set")
    if which == "fireworks" and not os.environ.get("FIREWORKS_API_KEY"):
        sys.exit("FIREWORKS_API_KEY is not set")

    store = FileStore(RUNS)
    agent = build(which)

    def charges() -> list[str]:
        return LEDGER.read_text().splitlines() if LEDGER.exists() else []

    if not resuming:
        RUNS.mkdir(parents=True, exist_ok=True)
        LEDGER.unlink(missing_ok=True)
        await store.delete(RUN_ID)

        # Crash after the first tool result is saved.
        original = agent._generate
        calls = {"n": 0}

        async def crash_after_two(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] > 2:
                raise RuntimeError("process killed")
            return await original(*args, **kwargs)

        agent._generate = crash_after_two

        print("--- first attempt (will crash) ---")
        try:
            await agent.run(
                "Look up customer Priya, then charge her card 2500.00.",
                run_id=RUN_ID, store=store,
            )
        except RuntimeError as e:
            print(f"  crashed: {e}")

        snap = await store.load(RUN_ID)
        print(f"\n  saved at step:    {snap.step}")
        print(f"  status:           {snap.status}")
        print(f"  completed tools:  {[c['name'] for c in snap.completed_calls.values()]}")
        print(f"  ledger:           {charges()}")
        print(f"\nnow run:  python examples/resume_demo.py {which} resume")
    else:
        before = charges()
        print("--- resuming ---")
        print(f"  ledger before:    {before}")

        run = await agent.resume(RUN_ID, store)

        after = charges()
        print(f"  ledger after:     {after}")
        print(f"\n  answer: {run.output[:200]}")
        print()
        if after == before:
            print("  PASS -- no tool was run twice")
        elif len(after) > len(before) and len([c for c in after if "CHARGED" in c]) > 1:
            print("  !! FAILED -- the card was charged twice")
        else:
            print(f"  new tool calls after resume: {len(after) - len(before)}")

    await agent.model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
