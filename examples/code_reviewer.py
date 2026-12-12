"""A code reviewer built with dragon, pointed at dragon itself.

    set -a && source .env && set +a
    python examples/code_reviewer.py src/dragon/store.py

Written as a dogfooding exercise, and it earned its place twice over. It
found a truncation bug in dragon's own adapter, and then it found three
real defects in store.py -- a TypeError leaking where a helpful ValueError
was intended, save() mutating the caller's snapshot, and an unguarded key
access. All three are fixed, with tests.

Note what the model needs: reasoning off. sarvam-105b reasons until the
token budget is gone and then returns nothing, at 4,096 tokens and at
32,000 alike.
"""

import asyncio
import subprocess
import sys
from pathlib import Path

from dragon import (
    Agent, Compactor, Logger, fetch_tool, sarvam, shell_verbs, sink, tool,
)

ROOT = Path("/Users/a/Projects/dragon-agent")


@tool
def list_files(directory: str = "src/dragon") -> str:
    """List Python files in a directory of the project."""
    base = (ROOT / directory).resolve()
    if not str(base).startswith(str(ROOT)):
        return "Refusing to look outside the project."
    if not base.exists():
        return f"No such directory: {directory}"
    files = sorted(p.relative_to(ROOT) for p in base.glob("*.py"))
    return "\n".join(f"{p}  ({p.stat if False else (ROOT / p).stat().st_size} bytes)"
                     for p in files) or "no python files"


@tool
def read_file(path: str) -> str:
    """Read a source file from the project."""
    target = (ROOT / path).resolve()
    if not str(target).startswith(str(ROOT)):
        return "Refusing to read outside the project."
    if not target.exists():
        return f"No such file: {path}"
    return target.read_text()


@tool
def search(pattern: str, directory: str = "src/dragon") -> str:
    """Search the project for a regular expression. Returns matching lines."""
    base = (ROOT / directory).resolve()
    if not str(base).startswith(str(ROOT)):
        return "Refusing to search outside the project."
    result = subprocess.run(
        ["grep", "-rn", "-E", pattern, str(base)],
        capture_output=True, text=True, timeout=30,
    )
    lines = result.stdout.splitlines()[:40]
    if not lines:
        return f"No matches for {pattern!r}"
    return "\n".join(line.replace(str(ROOT) + "/", "") for line in lines)


@tool
@sink(name="shell", allow=shell_verbs("pytest", "ruff", "ls", "wc"))
def run_tests(command: str) -> str:
    """Run the project's tests or linter. Read-only commands only."""
    result = subprocess.run(
        command.split(), capture_output=True, text=True,
        cwd=ROOT, timeout=180,
    )
    output = (result.stdout + result.stderr).strip()
    return output[-2000:] if output else "(no output)"


async def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "src/dragon/taint.py"

    compactor = Compactor(max_tokens=20_000, keep_recent=4,
                          externalise_above=3_000)

    agent = Agent(
        # sarvam-105b reasons heavily: reasoning tokens count against
        # max_tokens, and at the default 4,096 it spent the entire budget
        # thinking and returned nothing.
        model=sarvam("sarvam-105b", max_tokens=16_000,
                     extra_body={"reasoning_effort": "none"}),
        tools=[list_files, read_file, search, run_tests,
               fetch_tool(compactor.store)],
        compactor=compactor,
        middleware=[Logger()],
        instructions=(
            "You are a careful code reviewer.\n\n"
            "Read the file, then reply with ONLY a numbered list of real "
            "defects -- each one a single paragraph naming the symbol and "
            "line, what goes wrong, and when. No preamble, no deliberation, "
            "no 'let me check'. Do not show your working: if you are unsure "
            "about a finding, leave it out.\n\n"
            "A defect is something that produces wrong behaviour. Style, "
            "naming and formatting are not defects. Three solid findings "
            "beat ten speculative ones.\n\n"
            "If a tool result says its output was stored to save context, "
            "search it rather than reading it back whole."
        ),
        max_steps=15,
    )

    def show(step):
        for c in step.message.tool_calls:
            args = str(c.arguments)[:70]
            print(f"  [{step.index}] -> {c.name}({args})")
        for r in step.results:
            mark = "ok" if r.ok else "BLOCKED"
            print(f"  [{step.index}] <- {mark}: {len(r.content):,} chars")

    agent.on_step = show
    agent.on_compaction = lambda r: print(f"  [compacted] {r}")

    print(f"--- reviewing {target} ---\n")
    run = await agent.run(f"Review {target} and report any real defects.")

    print(f"\n{'=' * 60}")
    print(run.output)
    print("=" * 60)
    print(f"steps: {len(run.steps)}  tools: {len(run.tool_calls)}  "
          f"usage: {run.usage}")

    await agent.model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
