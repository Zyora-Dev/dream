"""Keeping a long run inside the context window.

An agent that runs for thirty steps accumulates more history than the model
can hold. The naive fix -- drop the oldest messages -- throws away the goal
and the early findings, and the agent forgets what it was doing.

dragon drops in this order, cheapest first:

1. **Externalise large tool outputs.** One file read can fill a window on
   its own. The content is stored and replaced with a handle the model can
   fetch again. Lossless, and usually enough.
2. **Summarise the middle.** Old turns become a short recap, produced by
   the model itself. Recent turns stay verbatim.
3. **Never touch the goal.** The first user message is pinned and survives
   every pass, because an agent that forgets its task is worse than one
   that runs out of room.

Token counts here are estimates. Counting exactly requires the provider's
tokeniser, which differs per model and would mean a dependency per
provider; an estimate that errs high is enough to decide when to compact.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .messages import Message, ToolResult, system, user
from .tools import ToolError
from .tools import tool as tool_decorator

# Roughly 4 characters per token for English, less for code and JSON. The
# estimate deliberately errs high so compaction triggers early rather than
# after a request has already been rejected.
CHARS_PER_TOKEN = 3.6

# How much of a stored output fetch_output returns at once. Small enough
# that a fetch cannot re-overflow the window it was meant to protect.
PAGE_CHARS = 4_000


def estimate_tokens(text: str) -> int:
    """A cheap upper-ish bound on the tokens in a string."""
    return int(len(text) / CHARS_PER_TOKEN) + 1


def message_tokens(message: Message) -> int:
    """Estimate one message, including its tool calls and results."""
    total = estimate_tokens(message.content or "")
    for call in message.tool_calls:
        total += estimate_tokens(call.name) + estimate_tokens(str(call.arguments))
        total += 8                       # per-call wire overhead
    for result in message.tool_results:
        total += estimate_tokens(result.content or "")
        total += 8
    return total + 4                     # per-message role framing


def conversation_tokens(messages: list[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


@dataclass
class Store_:
    """Placeholder so type checkers see the shape; see ContentStore."""


class ContentStore:
    """Holds externalised tool output so the model can fetch it back.

    Kept in memory by default. A long-running service would back this with
    the same store used for snapshots.
    """

    def __init__(self) -> None:
        self._content: dict[str, str] = {}
        self._by_content: dict[str, str] = {}

    def put(self, content: str, name: str = "output") -> str:
        # Identical content gets the same handle. Without this a fetch-then-
        # compact cycle stores the same file on every pass: a live run
        # produced 12 entries for 3 files.
        existing = self._by_content.get(content)
        if existing is not None:
            return existing
        handle = f"{name}-{uuid.uuid4().hex[:8]}"
        self._content[handle] = content
        self._by_content[content] = handle
        return handle

    def get(self, handle: str) -> str | None:
        return self._content.get(handle)

    def handles(self) -> list[str]:
        return list(self._content)

    def __len__(self) -> int:
        return len(self._content)


def _placeholder(content: str, handle: str, size: int) -> str:
    """What the model sees in place of a large output.

    A bare "stored as X" taught a live agent only that it should fetch the
    content back, which compaction then removed again -- eight rounds and
    29,000 wasted tokens. So the placeholder shows the head and the tail,
    says how to search rather than page, and states plainly that fetching
    the whole thing is not possible.
    """
    lines = content.splitlines()
    head = "\n".join(lines[:12])[:700]
    tail = "\n".join(lines[-6:])[:400] if len(lines) > 18 else ""

    parts = [
        f"[{size:,} tokens ({len(lines):,} lines) stored as '{handle}' to "
        "save context. The full text is NOT in this conversation and cannot "
        "be restored in one piece.]",
        "",
        "--- first lines ---",
        head,
    ]
    if tail:
        parts += ["", "--- last lines ---", tail]
    parts += [
        "",
        f"[To look inside, search it: fetch_output('{handle}', search='...'). "
        "That returns only matching lines and is far cheaper than paging. "
        f"To read sequentially: fetch_output('{handle}', page=1).]",
    ]
    return "\n".join(parts)


@dataclass
class CompactionResult:
    """What a compaction pass changed, so it can be reported rather than hidden."""

    messages: list[Message]
    before: int
    after: int
    externalised: int = 0
    summarised: int = 0
    summary: str = ""

    @property
    def saved(self) -> int:
        return self.before - self.after

    def __str__(self) -> str:
        parts = [f"{self.before:,} -> {self.after:,} tokens"]
        if self.externalised:
            parts.append(f"{self.externalised} output(s) externalised")
        if self.summarised:
            parts.append(f"{self.summarised} message(s) summarised")
        return ", ".join(parts)


@dataclass
class Compactor:
    """Decides when a conversation is too long, and what to drop.

        agent = Agent(model=..., compactor=Compactor(max_tokens=8000))

    Nothing is dropped until `max_tokens` is exceeded, so short runs behave
    exactly as they did before.
    """

    max_tokens: int = 100_000
    """Compact once the conversation is estimated above this."""

    keep_recent: int = 6
    """Messages at the end kept verbatim. Must cover the current step."""

    externalise_above: int = 2_000
    """Tool results larger than this (in estimated tokens) become handles."""

    target_ratio: float = 0.6
    """Compact down to this fraction of max_tokens, so it is not re-triggered
    on the very next step."""

    store: ContentStore = field(default_factory=ContentStore)

    def needs_compaction(self, messages: list[Message]) -> bool:
        return conversation_tokens(messages) > self.max_tokens

    def externalise(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Replace oversized tool results with handles.

        Lossless: the content is retrievable, and the model is told how.
        Recent messages are left alone, because the agent is probably still
        working with them.
        """
        # The recent window is protected, but not absolutely: a single
        # oversized output inside it can exceed the whole budget on its own,
        # and refusing to touch it means compaction silently does nothing.
        # Anything above the hard limit is externalised wherever it sits --
        # losslessly, so the model can still fetch it.
        hard_limit = max(self.externalise_above, int(self.max_tokens * 0.5))

        cutoff = max(0, len(messages) - self.keep_recent)
        out: list[Message] = []
        count = 0

        for index, message in enumerate(messages):
            if not message.tool_results:
                out.append(message)
                continue

            recent = index >= cutoff
            replaced: list[ToolResult] = []
            for result in message.tool_results:
                size = estimate_tokens(result.content or "")
                threshold = hard_limit if recent else self.externalise_above
                if size <= threshold:
                    replaced.append(result)
                    continue

                handle = self.store.put(result.content, result.name)
                replaced.append(
                    ToolResult(
                        call_id=result.call_id,
                        name=result.name,
                        content=_placeholder(result.content or "", handle, size),
                        ok=result.ok,
                    )
                )
                count += 1

            out.append(
                Message(
                    role=message.role,
                    content=message.content,
                    tool_calls=message.tool_calls,
                    tool_results=tuple(replaced),
                    usage=getattr(message, "usage", None),
                )
            )

        return out, count

    def split(self, messages: list[Message]) -> tuple[list[Message], list[Message], list[Message]]:
        """Divide into (pinned, compactable, recent).

        Pinned is the system prompt plus the first user message -- the goal.
        Recent is the tail kept verbatim. Everything between is fair game.
        """
        pinned: list[Message] = []
        rest: list[Message] = []
        seen_goal = False

        for message in messages:
            if message.role == "system" and not rest:
                pinned.append(message)
            elif message.role == "user" and not seen_goal:
                pinned.append(message)
                seen_goal = True
            else:
                rest.append(message)

        if len(rest) <= self.keep_recent:
            return pinned, [], rest
        return pinned, rest[: -self.keep_recent], rest[-self.keep_recent :]

    def describe(self, messages: list[Message]) -> str:
        """A text rendering of messages, for the summarising model to read."""
        lines: list[str] = []
        for message in messages:
            if message.role == "assistant" and message.tool_calls:
                for call in message.tool_calls:
                    lines.append(f"[called {call.name}({call.arguments})]")
            if message.content:
                lines.append(f"{message.role}: {message.content}")
            for result in message.tool_results:
                status = "" if result.ok else " (failed)"
                lines.append(f"[{result.name} returned{status}: {result.content[:500]}]")
        return "\n".join(lines)

    def summary_request(self, messages: list[Message], goal: str | None) -> list[Message]:
        """The prompt that asks a model to compress the middle of a run."""
        return [
            system(
                "You are compressing an agent's working history so it can "
                "continue within a smaller context. Preserve: facts "
                "discovered, values and identifiers, decisions made, what "
                "failed and why, and anything still outstanding. Drop: "
                "pleasantries, restatements, and reasoning that led nowhere. "
                "Write terse notes, not prose. Do not invent anything."
            ),
            user(
                (f"The agent's task is: {goal}\n\n" if goal else "")
                + "Compress this history:\n\n"
                + self.describe(messages)
            ),
        ]

    async def compact(
        self,
        messages: list[Message],
        goal: str | None = None,
        summarise: Callable[[list[Message]], Any] | None = None,
    ) -> CompactionResult:
        """Bring a conversation back under the limit.

        Externalises first, because that is lossless and often sufficient.
        Only summarises if still over budget, and only if a `summarise`
        callable is supplied -- summarising costs a model call, so dragon
        never does it behind your back.
        """
        before = conversation_tokens(messages)

        working, externalised = self.externalise(messages)
        target = int(self.max_tokens * self.target_ratio)
        now = conversation_tokens(working)

        # Summarising costs a model call. Only pay for it if the run is
        # still genuinely over budget -- not because externalising landed
        # just above an arbitrary target.
        if now <= self.max_tokens and externalised:
            return CompactionResult(
                messages=working,
                before=before,
                after=now,
                externalised=externalised,
            )

        if now <= target or summarise is None:
            return CompactionResult(
                messages=working,
                before=before,
                after=now,
                externalised=externalised,
            )

        pinned, middle, recent = self.split(working)
        if not middle:
            return CompactionResult(
                messages=working,
                before=before,
                after=conversation_tokens(working),
                externalised=externalised,
            )

        reply = await summarise(self.summary_request(middle, goal))
        text = getattr(reply, "content", str(reply)).strip()
        if not text:
            # A failed summary must not silently delete history.
            return CompactionResult(
                messages=working,
                before=before,
                after=conversation_tokens(working),
                externalised=externalised,
            )

        note = system(
            "Earlier in this run (compressed to save context):\n" + text
        )
        rebuilt = [*pinned, note, *recent]

        return CompactionResult(
            messages=rebuilt,
            before=before,
            after=conversation_tokens(rebuilt),
            externalised=externalised,
            summarised=len(middle),
            summary=text,
        )


def fetch_tool(store: ContentStore) -> Any:
    """A tool that reads back externalised output.

    Register it alongside your own tools when using a Compactor, or the
    handles in the conversation point at nothing:

        compactor = Compactor(max_tokens=8000)
        agent = Agent(
            model=...,
            tools=[your_tools, fetch_tool(compactor.store)],
            compactor=compactor,
        )
    """

    @tool_decorator(name="fetch_output")
    def fetch_output(handle: str, search: str = "", page: int = 1) -> str:
        """Read part of an output that was stored earlier to save context.

        Returns one page at a time, not the whole thing -- fetching a large
        output in full would immediately overflow the context again.

        handle: the handle shown in the earlier message.
        search: show only lines containing this text. Use it when you know
            what you are looking for; it is far cheaper than paging.
        page:   which page to read, starting at 1.
        """
        content = store.get(handle)
        if content is None:
            known = ", ".join(store.handles()[:5]) or "none"
            raise ToolError(
                f"No stored output named {handle!r}. "
                f"Known handles: {known}. "
                "Use the exact handle shown in the earlier message."
            )

        if search:
            lines = content.splitlines()
            hits = [f"{i + 1}: {line}" for i, line in enumerate(lines)
                    if search.lower() in line.lower()]
            if not hits:
                return (
                    f"No lines in '{handle}' contain {search!r}. "
                    f"The output has {len(lines):,} lines."
                )
            shown = hits[:40]
            more = f"\n[{len(hits) - len(shown)} more matching lines]" if len(hits) > len(shown) else ""
            return f"{len(hits)} matching line(s) in '{handle}':\n" + "\n".join(shown) + more

        pages = max(1, (len(content) + PAGE_CHARS - 1) // PAGE_CHARS)
        page = max(1, min(page, pages))
        start = (page - 1) * PAGE_CHARS
        body = content[start : start + PAGE_CHARS]

        header = f"['{handle}' page {page} of {pages}]"
        footer = (
            f"\n[Use page={page + 1} for more, or search='...' to find a "
            "specific line.]" if page < pages else ""
        )
        return f"{header}\n{body}{footer}"

    return fetch_output
