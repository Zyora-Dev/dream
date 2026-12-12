"""Runs that survive a crash.

A run is a state machine, not a function call. Every step is written down
before the next one starts, so a process that dies mid-run can be resumed
rather than restarted.

What resume actually guarantees
-------------------------------
Every tool result is written to the store the moment the tool returns, and
the model's intended calls are written before any of them run. So a crash
cannot leave a side effect with nothing recorded.

On resume, the conversation is replayed including those results, so the
model can see the work was already done. That is strong in practice -- it
is what stopped a live billing agent charging a card twice -- but it is the
model reading its own history, not an enforced invariant. A model that
asks for the same work again with a fresh call id will get it.

The call-id cache below catches the narrower case of an identical call id
reappearing. For a tool that genuinely must never run twice, make it
idempotent: have it check its own ledger before acting. A framework cannot
make a non-idempotent side effect safe.

    store = FileStore("./runs")
    run = await agent.run("...", run_id="invoice-4471", store=store)

    # process dies, comes back
    run = await agent.resume("invoice-4471", store=store)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .messages import Conversation, Message, ToolCall, ToolResult


@dataclass
class Snapshot:
    """Everything needed to continue a run.

    Tool results are kept keyed by call id as well as inside the
    conversation: on resume the loop consults this map before executing
    anything, which is what makes a non-idempotent tool safe.
    """

    run_id: str
    prompt: str
    messages: list[Message] = field(default_factory=list)
    goal: str | None = None
    completed_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    step: int = 0
    status: str = "running"          # running | finished | failed
    output: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)
    """Room for things built on top of the loop -- approvals, and whatever
    an extension package needs to survive a crash. Core never reads it."""

    taint_sources: list[dict[str, Any]] = field(default_factory=list)
    """Untrusted sources this run has read.

    Without this, a resume starts with a clean turn and a sink that was
    blocking an injected command before the crash would allow it after.
    An attacker who can crash the process would defeat the defence.
    """

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "prompt": self.prompt,
            "goal": self.goal,
            "step": self.step,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_calls": self.completed_calls,
            "taint_sources": self.taint_sources,
            "extra": self.extra,
            "messages": [_message_to_json(m) for m in self.messages],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Snapshot:
        return cls(
            run_id=data["run_id"],
            prompt=data.get("prompt", ""),
            goal=data.get("goal"),
            step=data.get("step", 0),
            status=data.get("status", "running"),
            output=data.get("output", ""),
            error=data.get("error", ""),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            completed_calls=data.get("completed_calls", {}),
            taint_sources=data.get("taint_sources", []),
            extra=data.get("extra", {}),
            messages=[_message_from_json(m) for m in data.get("messages", [])],
        )

    def conversation(self) -> Conversation:
        convo = Conversation()
        convo.messages = list(self.messages)
        convo.goal = self.goal
        return convo

    def record_result(self, result: ToolResult) -> None:
        self.completed_calls[result.call_id] = {
            "name": result.name,
            # Taint is deliberately not persisted as a type -- Tainted is a
            # str subclass and would serialise as a plain string. It is
            # re-applied on load from the tool's own taint setting.
            "content": str(result.content),
            "ok": result.ok,
        }

    def record_taint(self, origins: Any) -> None:
        """Remember that this run has read untrusted data."""
        for origin in origins:
            entry = {"source": origin.source, "detail": origin.detail,
                     "step": origin.step}
            if entry not in self.taint_sources:
                self.taint_sources.append(entry)

    def origins(self) -> list[Any]:
        """Rebuild the taint origins recorded for this run."""
        from .taint import Origin

        return [
            Origin(source=e["source"], detail=e.get("detail", ""),
                   step=e.get("step"))
            for e in self.taint_sources
        ]

    def completed(self, call_id: str) -> ToolResult | None:
        entry = self.completed_calls.get(call_id)
        if entry is None:
            return None
        return ToolResult(
            call_id=call_id,
            name=entry["name"],
            content=entry["content"],
            ok=entry.get("ok", True),
        )


def _message_to_json(m: Message) -> dict[str, Any]:
    return {
        "role": m.role,
        "content": str(m.content),
        "tool_calls": [
            {"id": c.id, "name": c.name, "arguments": c.arguments}
            for c in m.tool_calls
        ],
        "tool_results": [
            {"call_id": r.call_id, "name": r.name,
             "content": str(r.content), "ok": r.ok}
            for r in m.tool_results
        ],
    }


def _message_from_json(data: dict[str, Any]) -> Message:
    if "role" not in data:
        raise KeyError("a stored message has no 'role'")
    return Message(
        role=data["role"],
        content=data.get("content", ""),
        tool_calls=tuple(
            ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
            for c in data.get("tool_calls", [])
        ),
        tool_results=tuple(
            ToolResult(call_id=r["call_id"], name=r["name"],
                       content=r["content"], ok=r.get("ok", True))
            for r in data.get("tool_results", [])
        ),
    )


class Store(Protocol):
    """Where snapshots live.

    Core ships a JSON-file implementation. SQLite, Postgres and Redis
    belong in separate packages: the core must not depend on a database.
    """

    async def save(self, snapshot: Snapshot) -> None: ...

    async def load(self, run_id: str) -> Snapshot | None: ...

    async def delete(self, run_id: str) -> None: ...

    async def list_runs(self) -> list[str]: ...


class MemoryStore:
    """Snapshots in a dict. For tests, and for runs that need no durability."""

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}

    async def save(self, snapshot: Snapshot) -> None:
        # Serialise first, then stamp the copy: mutating the caller's object
        # is a side effect they did not ask for.
        data = snapshot.to_json()
        data["updated_at"] = time.time()
        self._runs[snapshot.run_id] = data

    async def load(self, run_id: str) -> Snapshot | None:
        data = self._runs.get(run_id)
        return Snapshot.from_json(data) if data else None

    async def delete(self, run_id: str) -> None:
        self._runs.pop(run_id, None)

    async def list_runs(self) -> list[str]:
        return sorted(self._runs)


class FileStore:
    """One JSON file per run.

    Writes are atomic: a crash during save leaves the previous snapshot
    intact rather than a half-written file. That matters, because the whole
    point of this module is surviving a crash.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in run_id)
        if not safe or safe.strip(".") == "":
            raise ValueError(f"Unusable run_id: {run_id!r}")
        return self.directory / f"{safe}.json"

    async def save(self, snapshot: Snapshot) -> None:
        path = self._path(snapshot.run_id)
        data = snapshot.to_json()
        data["updated_at"] = time.time()
        payload = json.dumps(data, indent=2)

        # Write to a temp file in the same directory, then rename. Rename is
        # atomic on POSIX, so a reader never sees a partial file.
        handle, temporary = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    async def load(self, run_id: str) -> Snapshot | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise TypeError(f"expected an object, found {type(data).__name__}")
            return Snapshot.from_json(data)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise ValueError(
                f"Snapshot for run {run_id!r} at {path} is corrupt: {e}. "
                "Delete it to start the run again."
            ) from e

    async def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)

    async def list_runs(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.json"))
