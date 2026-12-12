"""Run a real agent against Fireworks or Sarvam.

    export FIREWORKS_API_KEY=...        # or SARVAM_API_KEY=...
    python examples/live_test.py fireworks
    python examples/live_test.py sarvam
"""

import asyncio
import os
import sys

from dragon import Agent, fireworks, sarvam, tool


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    data = {"chennai": "32 degrees, humid", "delhi": "18 degrees, hazy"}
    return data.get(city.lower(), f"No data for {city}")


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


async def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "fireworks"

    if which == "fireworks":
        if not os.environ.get("FIREWORKS_API_KEY"):
            sys.exit("FIREWORKS_API_KEY is not set")
        model = fireworks(
            os.environ.get(
                "FIREWORKS_MODEL", "accounts/fireworks/models/kimi-k2-instruct-0905"
            )
        )
    else:
        if not os.environ.get("SARVAM_API_KEY"):
            sys.exit("SARVAM_API_KEY is not set")
        model = sarvam(os.environ.get("SARVAM_MODEL", "sarvam-105b"))

    def show(step):
        for c in step.message.tool_calls:
            print(f"  [{step.index}] -> {c.name}({c.arguments})")
        for r in step.results:
            mark = "ok" if r.ok else "FAILED"
            print(f"  [{step.index}] <- {mark}: {r.content}")

    agent = Agent(
        model=model,
        tools=[get_weather, add],
        instructions="You are concise. Use tools when they help.",
        on_step=show,
    )  # taint_tools and strict_sinks default to True

    print(f"--- {which}: {model.model} ---")
    run = await agent.run(
        "What's the weather in Chennai and in Delhi? "
        "Also, what is 142 plus 877?"
    )
    print(f"\nanswer: {run.output}")
    print(f"steps: {len(run.steps)}  tool calls: {len(run.tool_calls)}")
    print(f"usage: {run.usage}")
    for step in run.steps:
        if step.usage:
            print(f"  step {step.index}: {step.usage.tokens:,} tokens")
    # Rates are yours to supply; dragon ships no price table.
    print(f"cost at 0.5/2.0 per million: "
          f"${run.usage.cost(prompt_per_million=0.5, completion_per_million=2.0):.6f}")
    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
