"""What an agent emits while it is working.

A streaming API that yields only text cannot show an agent calling a tool,
being blocked by a sink, or finishing a step -- which is most of what an
agent does. So the stream carries typed events, and plain text is a
convenience built on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .messages import Message, ToolCall, ToolResult


@dataclass(frozen=True, kw_only=True)
class Event:
    """Base class. Every event knows which step it belongs to.

    Events are keyword-only: a positional API would freeze field order
    across every subclass, and ordering is not meaningful here.
    """

    step: int = 0


@dataclass(frozen=True, kw_only=True)
class RunStarted(Event):
    prompt: str


@dataclass(frozen=True, kw_only=True)
class StepStarted(Event):
    pass


@dataclass(frozen=True, kw_only=True)
class TextDelta(Event):
    """A fragment of the model's reply."""

    text: str


@dataclass(frozen=True, kw_only=True)
class ReasoningDelta(Event):
    """A fragment of the model's thinking, where the provider exposes it.

    Sarvam sends these as delta.reasoning_content before any reply text.
    Kept separate so a UI can show or hide them independently.
    """

    text: str


@dataclass(frozen=True, kw_only=True)
class ToolCallDelta(Event):
    """A fragment of a tool call being assembled.

    Arguments arrive in pieces across chunks and are not valid JSON until
    the last one lands. Useful for showing "calling get_weather..." early;
    do not try to parse `arguments_fragment`.
    """

    index: int
    name: str = ""
    arguments_fragment: str = ""


@dataclass(frozen=True, kw_only=True)
class ToolStarted(Event):
    call: ToolCall


@dataclass(frozen=True, kw_only=True)
class ToolFinished(Event):
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True, kw_only=True)
class SinkBlocked(Event):
    """A sink refused a call. Worth surfacing: it is not an ordinary error."""

    call: ToolCall
    reason: str
    sources: str = ""


@dataclass(frozen=True, kw_only=True)
class StepFinished(Event):
    message: Message
    results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Usage(Event):
    """Token counts, when the provider reports them."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    calls: int = 0
    """How many model calls these counts cover."""

    def __add__(self, other: Usage | None) -> Usage:
        if other is None:
            return self
        return Usage(
            step=max(self.step, other.step),
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            # Providers do not always report total_tokens, and when they do
            # it is not always prompt + completion. Prefer what they said.
            total_tokens=(
                self.total_tokens + other.total_tokens
                if (self.total_tokens or other.total_tokens)
                else 0
            ),
            # A Usage built straight from a provider response carries
            # calls=0 but represents one call. Count it as one; an already
            # accumulated total keeps its own count.
            calls=(self.calls or (1 if self.tokens else 0))
            + (other.calls or (1 if other.tokens else 0)),
        )

    __radd__ = __add__

    @property
    def tokens(self) -> int:
        """Total tokens, computed if the provider did not report a total."""
        return self.total_tokens or (self.prompt_tokens + self.completion_tokens)

    def cost(self, prompt_per_million: float, completion_per_million: float) -> float:
        """Spend for these counts, at rates you supply.

        dragon ships no price table on purpose: prices change often and vary
        by region and contract, so a built-in one would be wrong within
        weeks. Pass the rates you are actually charged.

            run.usage.cost(prompt_per_million=0.5, completion_per_million=1.5)
        """
        return (
            self.prompt_tokens * prompt_per_million
            + self.completion_tokens * completion_per_million
        ) / 1_000_000

    def __str__(self) -> str:
        return (
            f"{self.tokens:,} tokens "
            f"({self.prompt_tokens:,} in, {self.completion_tokens:,} out"
            f"{f', {self.calls} calls' if self.calls else ''})"
        )


@dataclass(frozen=True, kw_only=True)
class RunFinished(Event):
    output: str
    stopped_at_limit: bool = False
    usage: Usage | None = None


@dataclass(frozen=True, kw_only=True)
class RunFailed(Event):
    """The model could not be reached. Tool failures are not this."""

    error: str
