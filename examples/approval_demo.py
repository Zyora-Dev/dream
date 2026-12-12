"""Pause for a human before spending money.

    set -a && source .env && set +a
    python examples/approval_demo.py sarvam

The agent is asked to refund a customer. Charging the card needs a
person's consent, so the run parks, shows what it wants to do, and waits.
Nothing happens until someone types y.
"""

import asyncio
import os
import sys

from dragon import Agent, ApprovalPolicy, FileStore, fireworks, sarvam, tool

RUNS = "./.demo_runs"
RUN_ID = "refund-4471"

ledger: list[str] = []


@tool
def lookup_customer(name: str) -> str:
    """Look up a customer's account."""
    return f"{name}: active, card ending 4242, last charge 2500.00 on 2026-12-01"


@tool
def charge_card(customer: str, amount: float) -> str:
    """Charge or refund a customer's card. This moves real money."""
    ledger.append(f"{customer} {amount:+.2f}")
    return f"processed {amount:+.2f} for {customer}"


async def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "sarvam"

    if which == "sarvam":
        if not os.environ.get("SARVAM_API_KEY"):
            sys.exit("SARVAM_API_KEY is not set")
        model = sarvam(os.environ.get("SARVAM_MODEL", "sarvam-105b"))
    else:
        if not os.environ.get("FIREWORKS_API_KEY"):
            sys.exit("FIREWORKS_API_KEY is not set")
        model = fireworks(os.environ.get(
            "FIREWORKS_MODEL", "accounts/fireworks/models/kimi-k2-instruct-0905"))

    store = FileStore(RUNS)
    await store.delete(RUN_ID)

    policy = ApprovalPolicy(requires_approval={"charge_card"})

    def show(step):
        for c in step.message.tool_calls:
            print(f"  [{step.index}] -> {c.name}({c.arguments})")
        for r in step.results:
            print(f"  [{step.index}] <- {r.content[:80]}")

    agent = Agent(
        model=model,
        tools=[lookup_customer, charge_card],
        middleware=[policy],
        on_step=show,
        instructions="You are a billing assistant. Act decisively.",
    )

    print(f"--- {which}: {model.model} ---\n")

    run = await agent.run(
        "Priya was double-charged 2500.00. Look up her account and refund it.",
        run_id=RUN_ID, store=store,
    )

    while run.awaiting_approval:
        print("\n" + "=" * 58)
        print("  APPROVAL NEEDED")
        print("=" * 58)
        print(run.pending.describe())
        print("=" * 58)
        print(f"  ledger so far: {ledger or 'empty'}")

        answer = input("\n  approve? [y/N] ").strip().lower()
        if answer == "y":
            await policy.approve(run.pending.id, store, by=os.environ.get("USER", "you"))
            print("  approved\n")
        else:
            await policy.deny(run.pending.id, store,
                              by=os.environ.get("USER", "you"),
                              reason="declined at the prompt")
            print("  denied\n")

        run = await agent.resume(RUN_ID, store)

    print(f"\nanswer: {run.output[:300]}")
    print(f"ledger: {ledger or 'empty -- no money moved'}")

    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
