"""Asking a person before doing something consequential.

A sink that refuses is a dead end. Often the right answer is not "no" but
"ask someone" -- and a person may take hours to reply, so the agent cannot
sit in memory waiting. An approval suspends the run to the store and the
run is resumed once a decision is recorded.

    policy = ApprovalPolicy(requires_approval={"charge_card", "send_email"})
    agent = Agent(model=..., tools=[...], middleware=[policy])

    run = await agent.run("...", run_id="r1", store=store)
    if run.awaiting_approval:
        print(run.pending.describe())
        await policy.approve(run.pending.id, store, by="priya@example.com")
        run = await agent.resume("r1", store)

What makes this safe is that the decision is recorded before the tool
runs, not after: a crash between approving and acting leaves the approval
on record, and the resumed run reads it rather than asking again.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .hooks import Context, Middleware, Skip, Suspend
from .messages import ToolCall
from .store import Store


class ApprovalRequired(Suspend):
    """Raised to suspend a run until a person decides.

    Not an error: the run is paused and resumable, and the message says
    exactly how to continue it.
    """

    def __init__(self, request: ApprovalRequest) -> None:
        self.request = request
        super().__init__(
            f"'{request.tool}' needs approval before it can run.\n\n"
            f"{request.describe()}\n\n"
            f"  approve: await policy.approve({request.id!r}, store, by='you')\n"
            f"  deny:    await policy.deny({request.id!r}, store, by='you', "
            f"reason='...')\n"
            f"  then:    await agent.resume({request.run_id!r}, store)"
        )


@dataclass
class ApprovalRequest:
    """A pending decision about one tool call."""

    id: str
    run_id: str | None
    tool: str
    arguments: dict[str, Any]
    step: int
    goal: str | None = None
    reason: str = ""
    requested_at: float = field(default_factory=time.time)

    def describe(self) -> str:
        """What a person needs to see before deciding.

        Shows the goal as well as the call: "charge 2500.00" means something
        different when the task was "refund the duplicate payment".
        """
        lines = [f"  tool:      {self.tool}"]
        for key, value in self.arguments.items():
            shown = str(value)
            if len(shown) > 200:
                shown = shown[:200] + "..."
            lines.append(f"  {key + ':':<10} {shown}")
        if self.goal:
            lines.append(f"  task:      {self.goal}")
        if self.reason:
            lines.append(f"  because:   {self.reason}")
        lines.append(f"  step:      {self.step}")
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "tool": self.tool,
            "arguments": self.arguments,
            "step": self.step,
            "goal": self.goal,
            "reason": self.reason,
            "requested_at": self.requested_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ApprovalRequest:
        return cls(**data)


@dataclass
class Decision:
    """What a person decided, and who they were."""

    request_id: str
    approved: bool
    by: str = ""
    reason: str = ""
    decided_at: float = field(default_factory=time.time)

    def to_json(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "approved": self.approved,
            "by": self.by,
            "reason": self.reason,
            "decided_at": self.decided_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Decision:
        return cls(**data)


def _request_id(run_id: str | None, call: ToolCall) -> str:
    """A stable id for one call in one run.

    Keyed on what the call *does*, not on its id. A model generates a fresh
    call id every turn, so a resumed run would otherwise ask about the same
    action a second time -- and in testing it did exactly that, skipping an
    approved charge and then telling the user it had charged the card.

    Hashing the name and arguments means the same action in the same run
    matches its own approval, and a different action does not inherit one.
    """
    import hashlib
    import json

    payload = json.dumps(
        {"name": call.name, "arguments": call.arguments},
        sort_keys=True, default=str,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"{run_id or 'norun'}-{call.name}-{digest}"


@dataclass
class ApprovalPolicy(Middleware):
    """Suspends a run when a tool needs a person's consent.

    `requires_approval` names tools that always need it. `when` is for
    conditional rules -- approve small refunds automatically, escalate
    large ones:

        ApprovalPolicy(when=lambda call: call.arguments.get("amount", 0) > 1000)
    """

    requires_approval: Iterable[str] = ()
    when: Callable[[ToolCall], bool] | None = None
    after_untrusted_read: bool = False
    """Also require approval for any tool called after untrusted content was
    read -- the model may be acting on someone else's instructions."""

    name: str = "ApprovalPolicy"
    _decisions: dict[str, Decision] = field(default_factory=dict, init=False)
    _pending: dict[str, ApprovalRequest] = field(default_factory=dict, init=False)
    _requests: dict[str, ApprovalRequest] = field(default_factory=dict, init=False)
    _replayed: set[str] = field(default_factory=set, init=False)
    _running: set[str] = field(default_factory=set, init=False)
    """Call ids the policy itself is replaying right now, so its own
    before_tool hook does not skip the call it just handed over."""

    def __post_init__(self) -> None:
        self.requires_approval = set(self.requires_approval)

    def needs_approval(self, call: ToolCall) -> tuple[bool, str]:
        if call.name in self.requires_approval:
            return True, f"'{call.name}' always requires approval"
        if self.when is not None and self.when(call):
            return True, "a conditional approval rule matched this call"
        if self.after_untrusted_read:
            from .taint import turn_origins

            origins = turn_origins()
            if origins:
                sources = ", ".join(dict.fromkeys(o.source for o in origins))
                return True, (
                    f"this run has read untrusted content (from {sources}), "
                    "so the model may be acting on someone else's instructions"
                )
        return False, ""

    async def before_tool(self, ctx: Context) -> Skip | None:
        call = ctx.call
        if call is None:
            return None

        required, reason = self.needs_approval(call)
        if not required:
            return None

        request_id = _request_id(ctx.run_id, call)

        decided = self._decisions.get(request_id)
        if decided is not None:
            if decided.approved:
                if request_id in self._replayed and call.id not in self._running:
                    # Already carried out when the run resumed. Running it
                    # again would charge the card twice.
                    return Skip(
                        f"'{call.name}' was approved and has already been "
                        "carried out. Do not call it again; use the result "
                        "above.",
                        ok=True,
                    )
                return None
            return Skip(
                f"'{call.name}' was denied by {decided.by or 'a reviewer'}"
                + (f": {decided.reason}" if decided.reason else "")
                + ". Do not try it again; tell the user it was refused.",
                ok=False,
            )

        request = ApprovalRequest(
            id=request_id,
            run_id=ctx.run_id,
            tool=call.name,
            arguments=dict(call.arguments),
            step=ctx.step,
            goal=ctx.goal,
            reason=reason,
        )
        self._pending[request_id] = request
        self._requests[request_id] = request
        raise ApprovalRequired(request)

    # -- recording decisions ---------------------------------------------

    async def approve(self, request_id: str, store: Store | None = None,
                      by: str = "", reason: str = "") -> Decision:
        return await self._record(
            Decision(request_id=request_id, approved=True, by=by, reason=reason),
            store,
        )

    async def deny(self, request_id: str, store: Store | None = None,
                   by: str = "", reason: str = "") -> Decision:
        return await self._record(
            Decision(request_id=request_id, approved=False, by=by, reason=reason),
            store,
        )

    async def _record(self, decision: Decision, store: Store | None) -> Decision:
        # Read the request before removing it: it carries the run_id, and a
        # first version popped it first and then could not find the run.
        request = self._pending.get(decision.request_id)
        self._decisions[decision.request_id] = decision
        self._pending.pop(decision.request_id, None)

        if store is None:
            return decision

        # Written before the tool can run, so a crash between deciding and
        # acting leaves the decision on record rather than losing it.
        run_id = request.run_id if request else None
        if run_id is None:
            # The id is "<run>-<tool>-<digest>"; the run may contain dashes,
            # so strip the two known trailing parts rather than splitting.
            run_id = decision.request_id.rsplit("-", 2)[0]

        snapshot = await store.load(run_id)
        if snapshot is None:
            raise ValueError(
                f"Cannot record a decision for run {run_id!r}: no snapshot "
                "found. Approvals are stored with the run, so the run must "
                "have been started with run_id and store."
            )

        approvals = snapshot.extra.setdefault("approvals", {})
        approvals[decision.request_id] = decision.to_json()
        if request is not None:
            requests = snapshot.extra.setdefault("requests", {})
            requests[decision.request_id] = request.to_json()
            self._requests[decision.request_id] = request
        await store.save(snapshot)
        return decision

    def take_approved(self, run_id: str | None) -> list[ToolCall]:
        """Hand back approved calls that have not run, and mark them taken.

        Taking and marking happen together so a caller cannot do one
        without the other -- an earlier split version either ran a call
        twice or never ran it at all, depending on the order.
        """
        out: list[ToolCall] = []
        for request_id, decision in self._decisions.items():
            if not decision.approved or request_id in self._replayed:
                continue
            request = self._requests.get(request_id)
            if request is None or request.run_id != run_id:
                continue
            call = ToolCall(id=f"approved-{request_id[-8:]}", name=request.tool,
                            arguments=request.arguments)
            out.append(call)
            # Marked before the caller runs it: a crash mid-replay must not
            # leave the call eligible to run a second time. The call id is
            # whitelisted so this policy's own hook lets it through.
            self._replayed.add(request_id)
            self._running.add(call.id)
        return out

    def finish_replay(self) -> None:
        """Called once the replayed calls have run."""
        self._running.clear()

    def undecided(self, run_id: str | None) -> list[ApprovalRequest]:
        """Requests in this run that nobody has approved or denied."""
        return [
            request for request_id, request in self._requests.items()
            if request.run_id == run_id and request_id not in self._decisions
        ]

    def replayed_state(self) -> list[str]:
        return sorted(self._replayed)

    async def load_decisions(self, run_id: str, store: Store) -> int:
        """Read decisions recorded for a run. Called on resume."""
        snapshot = await store.load(run_id)
        if snapshot is None:
            return 0
        recorded = snapshot.extra.get("approvals", {})
        for request_id, data in recorded.items():
            self._decisions[request_id] = Decision.from_json(data)
        for request_id, data in snapshot.extra.get("requests", {}).items():
            self._requests[request_id] = ApprovalRequest.from_json(data)
        self._replayed |= set(snapshot.extra.get("replayed", []))
        return len(recorded)

    @property
    def pending(self) -> list[ApprovalRequest]:
        return list(self._pending.values())
