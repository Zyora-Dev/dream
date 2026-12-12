"""Run an agent past the context window and watch it keep working.

    set -a && source .env && set +a
    python examples/compaction_demo.py sarvam

The agent reads several large "files". Without compaction the conversation
outgrows the window and the request fails. With it, large outputs are
stored and replaced by handles the agent can fetch back.
"""

import asyncio
import os
import sys

from dragon import (
    Agent, Compactor, conversation_tokens, fetch_tool, fireworks, sarvam, tool,
)

# Each "file" is big enough that two of them swamp a small window.
FILES = {
    "config.yaml": "# configuration\n" + "setting: value\n" * 1200,
    "server.log": "\n".join(
        f"2026-12-12 10:{i:02d}:00 INFO request handled in {i * 3}ms"
        for i in range(1200)
    ) + "\n2026-12-12 10:47:00 ERROR connection refused: db-primary:5432",
    "notes.txt": "meeting notes\n" + "discussed the migration\n" * 1200,
}


@tool
def list_files() -> str:
    """List the files available to read."""
    return ", ".join(FILES)


@tool
def read_file(name: str) -> str:
    """Read a file in full."""
    return FILES.get(name, f"No file named {name}")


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

    # Deliberately small, so compaction is forced on a short run.
    compactor = Compactor(max_tokens=6_000, keep_recent=4,
                          externalise_above=1_500)

    def report(result):
        print(f"  [compacted] {result}")

    agent = Agent(
        model=model,
        tools=[list_files, read_file, fetch_tool(compactor.store)],
        compactor=compactor,
        on_compaction=report,
        instructions=(
            "You are a log analyst. When a tool result says its output was "
            "stored to save context, do NOT try to read the whole thing "
            "back -- search it with fetch_output(handle, search='...') for "
            "the term you care about. Then answer."
        ),
        max_steps=12,
    )

    print(f"--- {which}: {model.model} ---")
    print(f"context budget: {compactor.max_tokens:,} estimated tokens")
    print(f"the three files total "
          f"{sum(len(v) for v in FILES.values()) // 4:,} tokens\n")

    def show(step):
        for c in step.message.tool_calls:
            print(f"  [{step.index}] -> {c.name}({c.arguments})")
        for r in step.results:
            print(f"  [{step.index}] <- {len(r.content):,} chars")

    agent.on_step = show

    run = await agent.run(
        "Read the three files, then tell me what ERROR appears in "
        "server.log and what time it happened."
    )

    print(f"\nanswer: {run.output[:300]}")
    print(f"\nsteps: {len(run.steps)}")
    print(f"final conversation: {conversation_tokens(run.conversation.messages):,} tokens")
    print(f"outputs stored: {len(compactor.store)}  (3 files = no duplication)")
    print(f"usage: {run.usage}")

    answer = run.output.lower()
    correct = "connection refused" in answer or "10:47" in answer
    print(f"\n{'PASS -- found the error' if correct else 'did not find the error'}")

    await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
