"""Intercepting the loop from outside it.

dragon's core stays small by refusing to grow features that belong beside
it. Logging, tracing, caching, rate limiting, redaction, approval -- none
of those are the loop's business, and none of them should require editing
it.

A Middleware sees each stage of a run and may observe, modify, or stop it:

    class Redact(Middleware):
        async def before_tool(self, ctx):
            if "password" in str(ctx.call.arguments):
                return Skip("refusing to pass a credential to a tool")

Four hooks, named for when they fire. Each may return None to continue, or
a decision to change what happens next. Middlewares run in the order given,
and the first decision wins -- so put the strictest first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .messages import Conversation, Message, ToolCall, ToolResult


@dataclass
class Context:
    """What a hook is told about the stage it is intercepting.

    The same object is passed to before_ and after_ hooks for one stage, so
    a middleware can stash state on `scratch` and read it back.
    """

    run_id: str | None
    step: int
    conversation: Conversation
    messages: list[Message] = field(default_factory=list)
    call: ToolCall | None = None
    result: ToolResult | None = None
    reply: Message | None = None
    scratch: dict[str, Any] = field(default_factory=dict)

    @property
    def goal(self) -> str | None:
        return self.conversation.goal


@dataclass
class Skip:
    """Do not run this tool; use this result instead.

    The run continues, and the model is told what happened -- the same rule
    the rest of the loop follows.
    """

    content: str
    ok: bool = False


@dataclass
class Stop:
    """End the run now, with this as the output."""

    output: str
    reason: str = ""


@dataclass
class Replace:
    """Use this value in place of what the stage produced."""

    value: Any


Decision = Skip | Stop | Replace | None


class Suspend(Exception):
    """Raised by a middleware to park the run rather than fail it.

    The pipeline steps over an ordinary exception, because a bug in
    someone's logger must not end an agent. A Suspend is different: it is
    deliberate control flow, so it passes straight through.
    """


class Middleware:
    """Base class. Override only the hooks you need.

    Hooks may be sync or async; dragon awaits whatever is returned.
    """

    name: str = ""

    def __init__(self) -> None:
        if not self.name:
            self.name = type(self).__name__

    async def before_model(self, ctx: Context) -> Decision:
        """Before a model call. Replace(messages) rewrites what is sent."""
        return None

    async def after_model(self, ctx: Context) -> Decision:
        """After a model call. ctx.reply holds what came back."""
        return None

    async def before_tool(self, ctx: Context) -> Decision:
        """Before a tool runs. Skip() prevents it; Replace(args) rewrites them."""
        return None

    async def after_tool(self, ctx: Context) -> Decision:
        """After a tool ran. ctx.result holds what it returned."""
        return None

    async def on_step(self, ctx: Context) -> Decision:
        """After a step completes. ctx.scratch['step'] holds the Step."""
        return None

    async def on_sink_block(self, ctx: Context) -> Decision:
        """When a sink refused a call. ctx.scratch['error'] holds why.

        Separate from after_tool because a block is not an ordinary
        failure: it is the security boundary doing its job, and a UI
        usually wants to show it differently.
        """
        return None

    async def on_error(self, ctx: Context, error: Exception) -> Decision:
        """When a stage raised. Returning a decision swallows it."""
        return None


class Pipeline:
    """Runs middlewares in order and resolves their decisions.

    The first middleware to return a decision wins, and the rest are not
    consulted -- otherwise two middlewares could both claim to have handled
    the same stage and the result would depend on ordering nobody declared.
    """

    def __init__(self, middlewares: list[Middleware] | None = None) -> None:
        self.middlewares = list(middlewares or [])

    def add(self, middleware: Middleware) -> Pipeline:
        self.middlewares.append(middleware)
        return self

    def __len__(self) -> int:
        return len(self.middlewares)

    def __bool__(self) -> bool:
        return bool(self.middlewares)

    async def run(self, stage: str, ctx: Context) -> Decision:
        """Call `stage` on each middleware until one decides."""
        import asyncio

        for middleware in self.middlewares:
            hook = getattr(middleware, stage, None)
            if hook is None:
                continue
            try:
                decision = hook(ctx)
                if asyncio.iscoroutine(decision):
                    decision = await decision
            except Suspend:
                # Deliberate: the middleware is parking the run.
                raise
            except Exception as e:
                # A broken middleware must not take the run down with it.
                # Report it through the error hook and carry on.
                handled = await self._report(middleware, ctx, e)
                if handled is not None:
                    return handled
                continue
            if decision is not None:
                ctx.scratch.setdefault("decided_by", middleware.name)
                return decision
        return None

    async def _report(
        self, source: Middleware, ctx: Context, error: Exception
    ) -> Decision:
        import asyncio

        for middleware in self.middlewares:
            if middleware is source:
                continue
            try:
                decision = middleware.on_error(ctx, error)
                if asyncio.iscoroutine(decision):
                    decision = await decision
            except Exception:
                continue
            if decision is not None:
                return decision
        return None
