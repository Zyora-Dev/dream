"""Watch an agent work, token by token.

    set -a && source .env && set +a
    python examples/stream_demo.py sarvam
"""

import asyncio
import os
import sys

from dragon import (
    Agent, ReasoningDelta, RunFinished, SinkBlocked, StepStarted, TextDelta,
    ToolCallDelta, ToolFinished, ToolStarted, Usage, fireworks, sarvam, tool,
)


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city."""
    return {"chennai": "32 degrees, humid", "delhi": "18 degrees, hazy"}.get(
        city.lower(), f"No data for {city}"
    )


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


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

    agent = Agent(model=model, tools=[get_weather, add],
                  instructions="Be concise. Use tools when they help.")

    print(f"--- {which}: {model.model} ---\n")
    fragments = 0

    async for event in agent.stream(
        "Weather in Chennai and Delhi? Also what is 142 plus 877?"
    ):
        if isinstance(event, StepStarted):
            print(f"\n[step {event.step}]")
        elif isinstance(event, ReasoningDelta):
            print(f"\033[90m{event.text}\033[0m", end="", flush=True)
        elif isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
        elif isinstance(event, ToolCallDelta):
            fragments += 1
        elif isinstance(event, ToolStarted):
            print(f"  -> {event.call.name}({event.call.arguments})")
        elif isinstance(event, ToolFinished):
            print(f"  <- {event.result.content}")
        elif isinstance(event, SinkBlocked):
            print(f"  !! blocked: {event.reason[:70]}")
        elif isinstance(event, Usage):
            pass
        elif isinstance(event, RunFinished):
            print(f"\n\ntool-call fragments received: {fragments}")
            if event.usage:
                u = event.usage
                print(f"tokens: {u.prompt_tokens} in, {u.completion_tokens} out, "
                      f"{u.total_tokens} total")
            else:
                print("tokens: provider reported none")

    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
