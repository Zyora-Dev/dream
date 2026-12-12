"""Seeing what an agent did.

Production means debugging someone else's failed run at 2am, from logs,
without the person who wrote it. So a log line has to answer: which run,
which step, what was called, with what, what came back, how long, how many
tokens.

    agent = Agent(model=..., tools=[...], middleware=[Logger()])

Logging is a middleware rather than a feature of the loop: nothing about
the loop needs to know you are watching, and a logging bug cannot end a
run. Set `json=True` for machine-readable lines.
"""

from __future__ import annotations

import json as json_module
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .hooks import Context, Middleware

logger = logging.getLogger("dragon")

# Arguments and results that look like credentials never reach the log.
# Logs outlive the systems that wrote them and get shipped to places the
# original author never saw.
SENSITIVE = (
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "authorization", "auth", "credential", "private_key", "access_key",
    "session", "cookie", "ssn", "card_number", "cvv", "pin",
)


def redact(value: Any, keys: tuple[str, ...] = SENSITIVE) -> Any:
    """Replace credential-shaped values, recursing into containers."""
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            if any(s in str(key).lower() for s in keys):
                out[key] = "[redacted]"
            else:
                out[key] = redact(inner, keys)
        return out
    if isinstance(value, (list, tuple)):
        return type(value)(redact(v, keys) for v in value)
    return value


def shorten(text: str, limit: int) -> str:
    text = str(text).replace("\n", " ")
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [{len(text):,} chars]"


@dataclass
class Logger(Middleware):
    """Logs each stage of a run.

    Defaults are chosen for reading in a terminal. `json=True` emits one
    object per line for a log pipeline.
    """

    level: int = logging.INFO
    json: bool = False
    max_length: int = 200
    log_arguments: bool = True
    log_results: bool = True
    redact_keys: tuple[str, ...] = SENSITIVE
    name: str = "Logger"
    _started: dict[str, float] = field(default_factory=dict, init=False)

    def _emit(self, event: str, ctx: Context, **fields: Any) -> None:
        if self.json:
            payload = {
                "event": event,
                "run_id": ctx.run_id,
                "step": ctx.step,
                **fields,
            }
            logger.log(self.level, json_module.dumps(payload, default=str))
            return

        run = f"[{ctx.run_id}] " if ctx.run_id else ""
        detail = " ".join(f"{k}={v}" for k, v in fields.items() if v not in (None, ""))
        logger.log(self.level, f"{run}step {ctx.step} {event} {detail}".rstrip())

    async def before_model(self, ctx: Context) -> None:
        self._started[f"model-{ctx.step}"] = time.perf_counter()
        self._emit("model.start", ctx, messages=len(ctx.messages))

    async def after_model(self, ctx: Context) -> None:
        started = self._started.pop(f"model-{ctx.step}", None)
        elapsed = f"{time.perf_counter() - started:.2f}s" if started else None
        reply = ctx.reply
        usage = getattr(reply, "usage", None) if reply else None

        self._emit(
            "model.done", ctx,
            took=elapsed,
            tools=[c.name for c in reply.tool_calls] if reply else None,
            tokens=usage.tokens if usage else None,
            text=shorten(reply.content, self.max_length) if reply and reply.content else None,
        )

    async def before_tool(self, ctx: Context) -> None:
        if ctx.call is None:
            return
        self._started[f"tool-{ctx.call.id}"] = time.perf_counter()
        self._emit(
            "tool.start", ctx,
            tool=ctx.call.name,
            arguments=(redact(ctx.call.arguments, self.redact_keys)
                       if self.log_arguments else None),
        )

    async def after_tool(self, ctx: Context) -> None:
        if ctx.call is None or ctx.result is None:
            return
        started = self._started.pop(f"tool-{ctx.call.id}", None)
        elapsed = f"{time.perf_counter() - started:.2f}s" if started else None

        self._emit(
            "tool.done", ctx,
            tool=ctx.call.name,
            ok=ctx.result.ok,
            took=elapsed,
            result=(shorten(ctx.result.content, self.max_length)
                    if self.log_results else None),
        )

    async def on_error(self, ctx: Context, error: Exception) -> None:
        self._emit("error", ctx, type=type(error).__name__,
                   message=shorten(str(error), self.max_length))


def configure_logging(level: int = logging.INFO, json: bool = False) -> None:
    """Turn dragon's logging on, for a script that has no logging set up.

    An application with its own logging config should not call this; it
    should configure the "dragon" logger itself.
    """
    handler = logging.StreamHandler()
    if json:
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False
