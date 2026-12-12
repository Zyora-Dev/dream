"""Conversation state.

Everything in dragon is a transformation of a list of messages. This module
defines what a message is and nothing else -- no network, no model, no tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to run one tool.

    `id` correlates this call with the ToolResult that answers it. Providers
    assign it; we never invent one.
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """The outcome of running one tool call.

    A failure is a ToolResult with ok=False, not an exception. The loop feeds
    it back to the model as text so the model can correct itself.
    """

    call_id: str
    name: str
    content: str
    ok: bool = True


@dataclass(frozen=True)
class Message:
    """One turn in the conversation."""

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    usage: Any = None
    """Token counts for the call that produced this message, if reported.

    Typed loosely to keep this module free of an import cycle: events
    imports messages.
    """

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


def system(content: str) -> Message:
    return Message(role="system", content=content)


def user(content: str) -> Message:
    return Message(role="user", content=content)


def assistant(content: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> Message:
    return Message(role="assistant", content=content, tool_calls=tool_calls)


def tool(results: tuple[ToolResult, ...]) -> Message:
    return Message(role="tool", tool_results=results)


@dataclass
class Conversation:
    """An ordered list of messages, with the goal pinned.

    `goal` is the first user message. It is kept separately so that context
    compaction can drop old turns without ever losing what the agent was
    asked to do -- the failure mode where an agent forgets its task at step
    fifteen.
    """

    messages: list[Message] = field(default_factory=list)
    goal: str | None = None

    def append(self, message: Message) -> None:
        if message.role == "user" and self.goal is None:
            self.goal = message.content
        self.messages.append(message)

    def extend(self, messages: list[Message]) -> None:
        for m in messages:
            self.append(m)

    @property
    def last(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)
