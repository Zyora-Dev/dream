"""The loop.

The model picks a tool, we run it, we hand back the result, repeat. That is
the whole engine. Everything else in this file exists so that a failure
becomes a message the model can read instead of an exception that ends the
run.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from .adapters import ModelAdapter, ModelError, Retryable
from .approval import ApprovalRequest, ApprovalRequired
from .compaction import CompactionResult, Compactor
from .events import (
    Event,
    RunFailed,
    RunFinished,
    RunStarted,
    SinkBlocked,
    StepFinished,
    StepStarted,
    ToolFinished,
    ToolStarted,
    Usage,
)
from .hooks import Context, Middleware, Pipeline, Replace, Skip, Stop
from .messages import (
    Conversation,
    Message,
    ToolCall,
    ToolResult,
    system,
    tool,
    user,
)
from .store import Snapshot, Store
from .structured import OutputError, OutputSpec
from .taint import _origins_of as _taint_origins
from .taint import (
    clear_turn,
    guard_turn,
    mark_turn,
    model_advice,
    turn_origins,
)
from .taint import taint as mark_tainted
from .tools import Registry, ToolError, collect


@dataclass
class Step:
    """One turn of the loop, recorded.

    Kept as structured data rather than a log line: this is what you read
    when a run goes wrong, and what you would train on later.
    """

    index: int
    message: Message
    results: tuple[ToolResult, ...] = ()
    error: str | None = None

    @property
    def usage(self) -> Usage | None:
        """Tokens for the model call that produced this step."""
        return getattr(self.message, "usage", None)


@dataclass
class Run:
    """The outcome of one agent run."""

    output: str
    steps: list[Step]
    conversation: Conversation
    stopped_at_limit: bool = False
    value: BaseModel | None = None
    """The parsed result when run(output=...) was used, else None."""

    pending: ApprovalRequest | None = None
    """Set when the run stopped to wait for a person. See `awaiting_approval`."""

    usage: Usage = field(default_factory=lambda: Usage())
    """Tokens across every model call in this run.

    Zero when the provider reported nothing -- not every provider does.
    """

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [c for s in self.steps for c in s.message.tool_calls]

    @property
    def model_calls(self) -> int:
        return self.usage.calls

    @property
    def awaiting_approval(self) -> bool:
        """True when the run suspended to ask a person, and can be resumed."""
        return self.pending is not None


Hook = Callable[..., Awaitable[None] | None]


@dataclass
class Agent:
    """A model, some tools, and a loop between them.

        agent = Agent(model=fireworks("..."), tools=[get_weather])
        run = await agent.run("What's the weather in Chennai?")
    """

    model: ModelAdapter
    tools: Sequence[Callable[..., Any]] | Registry = ()
    instructions: str = ""
    max_steps: int = 20
    tool_timeout: float = 60.0
    max_retries: int = 3
    output_retries: int = 2
    """How many times to ask the model to fix malformed structured output."""

    compactor: Compactor | None = None
    """Keeps long runs inside the context window. None means never compact."""

    middleware: Sequence[Middleware] = ()
    """Intercept each stage of the loop from outside it.

    Logging, tracing, caching, rate limiting, redaction and approval all
    belong here rather than in the loop. See dragon.hooks.
    """

    on_compaction: Callable[[CompactionResult], None] | None = None
    """Shorthand for a middleware's on_compaction hook. Fine for a script;
    prefer middleware for anything you will maintain."""
    """Called after a compaction pass, so it is visible rather than silent."""
    # Secure by default. A dev who has not thought about injection gets the
    # strong configuration; opting out is explicit and has to be typed.
    taint_tools: bool | Sequence[str] = True
    strict_sinks: bool = True
    on_step: Hook | None = None
    on_sink_block: Callable[[ToolCall, Exception], None] | None = None
    _registry: Registry = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.tools, Registry):
            self._registry = self.tools
        else:
            self._registry = collect(list(self.tools))
        self._pipeline = Pipeline(list(self.middleware))

    async def run(
        self,
        prompt: str,
        conversation: Conversation | None = None,
        output: type[BaseModel] | None = None,
        run_id: str | None = None,
        store: Store | None = None,
    ) -> Run:
        """Run the agent until it answers or runs out of steps.

        Pass `output=SomeModel` to get a validated instance back on
        `run.value` instead of parsing `run.output` yourself.

        Pass `run_id` and `store` to make the run resumable: a snapshot is
        written after every step, and `agent.resume(run_id, store)` picks up
        where a crash left off without re-running completed tools.
        """
        spec = OutputSpec(model=output) if output is not None else None

        convo = conversation or Conversation()
        if not convo.messages and self.instructions:
            convo.append(system(self.instructions))
        convo.append(user(prompt))

        snapshot: Snapshot | None = None
        if store is not None:
            if run_id is None:
                raise ValueError(
                    "run_id is required when a store is given, so the run can "
                    "be found again: agent.run(..., run_id='invoice-4471')"
                )
            existing = await store.load(run_id)
            if existing is not None and existing.status == "running":
                raise ValueError(
                    f"Run {run_id!r} is already in progress. Use "
                    f"agent.resume({run_id!r}, store) to continue it, or "
                    f"await store.delete({run_id!r}) to start over."
                )
            snapshot = Snapshot(run_id=run_id, prompt=prompt)

        return await self._drive(prompt, convo, spec, snapshot, store, start=0,
                                 run_id=run_id)

    async def resume(self, run_id: str, store: Store,
                     output: type[BaseModel] | None = None) -> Run:
        """Continue a run that was interrupted.

        Tool calls that already completed are not executed again -- their
        recorded results are reused. This is what makes resume safe for a
        tool that sends an email or charges a card.
        """
        snapshot = await store.load(run_id)
        if snapshot is None:
            available = await store.list_runs()
            raise ValueError(
                f"No run named {run_id!r}. "
                f"Known runs: {', '.join(available) if available else 'none'}"
            )
        if snapshot.status == "finished":
            return Run(output=snapshot.output, steps=[],
                       conversation=snapshot.conversation())

        spec = OutputSpec(model=output) if output is not None else None
        snapshot.status = "running"

        # Restore turn taint before anything runs. Without this a resume
        # starts clean, and a sink that was blocking an injected command
        # before the crash would allow it afterwards.
        restored = snapshot.origins()
        if restored:
            clear_turn()
            mark_turn(restored)

        # A person may have approved something while the run was parked.
        for middleware in self.middleware:
            loader = getattr(middleware, "load_decisions", None)
            if loader is not None:
                await loader(run_id, store)

        # A run with an outstanding request must not carry on. The model
        # sees the NOT RUN result, gives up, answers, and the run is marked
        # finished -- quietly abandoning the thing a person was asked about.
        for middleware in self.middleware:
            outstanding = getattr(middleware, "undecided", None)
            if outstanding is None:
                continue
            waiting = outstanding(run_id)
            if waiting:
                return Run(
                    output="",
                    steps=[],
                    conversation=snapshot.conversation(),
                    pending=waiting[0],
                )

        # Run what was approved, before asking the model anything. Leaving
        # it to the model is not safe: live, sarvam-105b saw its earlier
        # request in the history, assumed it had worked, and reported a
        # 2,500 refund that had not happened.
        convo = snapshot.conversation()
        for middleware in self.middleware:
            take = getattr(middleware, "take_approved", None)
            if take is None:
                continue
            approved = take(run_id)
            if not approved:
                continue

            state = getattr(middleware, "replayed_state", None)
            if state is not None:
                snapshot.extra["replayed"] = state()
            await store.save(snapshot)

            try:
                results = await self._run_tools(
                    tuple(approved), snapshot, store, convo
                )
            finally:
                done = getattr(middleware, "finish_replay", None)
                if done is not None:
                    done()
            convo.append(tool(results))
            snapshot.messages = list(convo.messages)
            await store.save(snapshot)

        return await self._drive(
            snapshot.prompt, convo, spec, snapshot, store,
            start=snapshot.step, run_id=run_id,
        )

    async def _drive(
        self,
        prompt: str,
        convo: Conversation,
        spec: OutputSpec | None,
        snapshot: Snapshot | None,
        store: Store | None,
        start: int,
        run_id: str | None = None,
    ) -> Run:

        # Providers without native schema support need the shape in words.
        if spec is not None and not getattr(
            self.model, "native_structured_output", False
        ):
            convo.append(system(spec.instruction()))

        schemas = self._registry.schemas()
        steps: list[Step] = []
        spent = Usage()
        if start == 0:
            clear_turn()

        for index in range(start, self.max_steps):
            # Structured output is requested only once the model has had a
            # chance to gather its facts. Constraining the FIRST call forces
            # it to emit a conforming object before any tool has run, and a
            # model with nothing to ground it invents one: sarvam-105b
            # returned a well-formed invoice for "Acme Corp" from an email
            # that named no such vendor.
            wants_output = spec if (spec is not None and not schemas) else None
            await self._compact(convo)

            ctx = Context(run_id=run_id, step=index,
                          conversation=convo, messages=list(convo.messages))
            decision = await self._pipeline.run("before_model", ctx)
            if isinstance(decision, Stop):
                return Run(output=decision.output, steps=steps,
                           conversation=convo, usage=spent)
            if isinstance(decision, Replace):
                ctx.messages = list(decision.value)

            try:
                reply = await self._generate(ctx.messages, schemas, wants_output)
            except ValueError as e:
                # The model emitted a malformed tool call. Tell it so, and
                # let it try again -- this is recoverable, not fatal.
                note = Message(role="user", content=f"Error: {e}. Please try again.")
                convo.append(note)
                steps.append(Step(index=index, message=note, error=str(e)))
                continue

            ctx.reply = reply
            decision = await self._pipeline.run("after_model", ctx)
            if isinstance(decision, Stop):
                return Run(output=decision.output, steps=steps,
                           conversation=convo, usage=spent)
            if isinstance(decision, Replace):
                reply = decision.value

            convo.append(reply)
            spent = spent + getattr(reply, "usage", None)

            if not reply.wants_tools:
                steps.append(Step(index=index, message=reply))
                await self._notify(steps[-1])

                if spec is None:
                    await self._finish(snapshot, store, convo, index, reply.content)
                    return Run(output=reply.content, steps=steps,
                               conversation=convo, usage=spent)

                # The model has finished gathering. Now ask for the shape,
                # with everything it found already in the conversation.
                if schemas and wants_output is None:
                    convo.append(user(
                        "Now return the result as a JSON object matching the "
                        "required schema. Use only facts established above; "
                        "do not invent values."
                    ))
                    reply = await self._generate(convo.messages, [], spec)
                    convo.append(reply)
                    steps.append(Step(index=index, message=reply))

                value, repaired = await self._parse_output(spec, reply, convo, [],
                                                           steps, index)
                await self._finish(snapshot, store, convo, index, repaired.content)
                return Run(
                    output=repaired.content,
                    steps=steps,
                    conversation=convo,
                    value=value,
                    usage=spent + self._repair_usage(steps, len(steps)),
                )

            # Save the intended calls before running them. A crash inside a
            # tool then leaves a record of what was attempted, instead of a
            # side effect with nothing written down.
            await self._checkpoint(snapshot, store, convo, index)
            try:
                results = await self._run_tools(
                    reply.tool_calls, snapshot, store, convo, run_id
                )
            except ApprovalRequired as waiting:
                # Not a failure: the run is parked until a person decides.
                #
                # Every tool call the model made must be answered, including
                # the one that triggered this. A dangling call left the
                # resumed model assuming the tool had succeeded: live, it
                # announced a 2,500 refund that never happened.
                parked = tuple(
                    ToolResult(
                        call_id=c.id,
                        name=c.name,
                        content=(
                            f"NOT RUN: '{c.name}' is waiting for a person to "
                            "approve it. Nothing has happened yet. Do not "
                            "describe this as done, and do not call it again "
                            "-- the run will continue once a decision is "
                            "recorded."
                        ),
                        ok=False,
                    )
                    for c in reply.tool_calls
                )
                convo.append(tool(parked))
                steps.append(Step(index=index, message=reply, results=parked))

                # Record the request itself, not just the conversation.
                # Without this nothing outside the process can see what is
                # waiting: `dragon pending` found nothing to approve.
                if snapshot is not None:
                    requests = snapshot.extra.setdefault("requests", {})
                    requests[waiting.request.id] = waiting.request.to_json()
                await self._checkpoint(snapshot, store, convo, index)
                return Run(
                    output="",
                    steps=steps,
                    conversation=convo,
                    usage=spent,
                    pending=waiting.request,
                )
            # Once an untrusted result enters the conversation, every later
            # tool call in this run is downstream of it.
            for result in results:
                origins = _taint_origins(result.content)
                if origins:
                    mark_turn(origins)
                    if snapshot is not None:
                        snapshot.record_taint(origins)
            convo.append(tool(results))
            step = Step(index=index, message=reply, results=results)
            steps.append(step)
            await self._notify(step)
            await self._checkpoint(snapshot, store, convo, index + 1, results)

        # Out of steps. Report it rather than pretending the run finished.
        last = convo.last
        output = last.content if last and last.role == "assistant" else ""
        if snapshot is not None and store is not None:
            snapshot.messages = list(convo.messages)
            snapshot.step = self.max_steps
            snapshot.status = "finished"
            snapshot.output = output
            snapshot.error = "stopped at step limit"
            await store.save(snapshot)
        return Run(
            output=output, steps=steps, conversation=convo,
            stopped_at_limit=True, usage=spent,
        )

    async def stream(self, prompt: str,
                     conversation: Conversation | None = None) -> AsyncIterator[Event]:
        """Run the agent, yielding events as they happen.

            async for event in agent.stream("What's the weather?"):
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)

        The same loop as run(), but every stage is observable: text
        fragments, tool calls starting and finishing, sinks blocking, and
        token usage. For plain text, use stream_text().
        """
        if not hasattr(self.model, "stream"):
            raise ModelError(
                f"{type(self.model).__name__} does not support streaming. "
                "Use agent.run() instead, or give the adapter a stream() method."
            )

        convo = conversation or Conversation()
        if not convo.messages and self.instructions:
            convo.append(system(self.instructions))
        convo.append(user(prompt))

        schemas = self._registry.schemas()
        clear_turn()
        total = Usage()

        yield RunStarted(step=0, prompt=prompt)

        for index in range(self.max_steps):
            yield StepStarted(step=index)

            reply: Message | None = None
            try:
                async for item in self.model.stream(convo.messages, schemas):
                    if isinstance(item, Message):
                        reply = item
                    elif isinstance(item, Usage):
                        total = total + item
                        yield Usage(
                            step=index,
                            prompt_tokens=item.prompt_tokens,
                            completion_tokens=item.completion_tokens,
                            total_tokens=item.total_tokens,
                        )
                    else:
                        # Re-emit with the real step number attached.
                        yield type(item)(**{**item.__dict__, "step": index})
            except ValueError as e:
                note = Message(role="user", content=f"Error: {e}. Please try again.")
                convo.append(note)
                continue
            except ModelError as e:
                yield RunFailed(step=index, error=str(e))
                return

            if reply is None:
                yield RunFailed(step=index, error="Stream ended without a message")
                return

            convo.append(reply)

            if not reply.wants_tools:
                yield StepFinished(step=index, message=reply)
                yield RunFinished(step=index, output=reply.content,
                                  usage=total if total.total_tokens else None)
                return

            for call in reply.tool_calls:
                yield ToolStarted(step=index, call=call)

            results = await self._run_tools(reply.tool_calls)

            for call, result in zip(reply.tool_calls, results, strict=True):
                if not result.ok and result.content.startswith("BLOCKED:"):
                    sources = ", ".join(
                        dict.fromkeys(o.source for o in turn_origins())
                    )
                    yield SinkBlocked(step=index, call=call,
                                      reason=result.content, sources=sources)
                else:
                    yield ToolFinished(step=index, call=call, result=result)

            for result in results:
                origins = _taint_origins(result.content)
                if origins:
                    mark_turn(origins)
            convo.append(tool(results))
            yield StepFinished(step=index, message=reply, results=results)

        last = convo.last
        yield RunFinished(
            step=self.max_steps - 1,
            output=last.content if last and last.role == "assistant" else "",
            stopped_at_limit=True,
            usage=total if total.total_tokens else None,
        )

    async def stream_text(self, prompt: str,
                          conversation: Conversation | None = None) -> AsyncIterator[str]:
        """Yield only the model's reply text, for the simple case.

            async for chunk in agent.stream_text("Hello"):
                print(chunk, end="", flush=True)
        """
        from .events import TextDelta

        async for event in self.stream(prompt, conversation):
            if isinstance(event, TextDelta):
                yield event.text

    async def _compact(self, convo: Conversation) -> None:
        """Shrink the conversation if it has outgrown the window.

        The goal is pinned and never dropped: an agent that forgets its task
        at step thirty is worse than one that runs out of room.
        """
        if self.compactor is None:
            return
        if not self.compactor.needs_compaction(convo.messages):
            return

        async def summarise(messages: list[Message]) -> Message:
            return await self.model.generate(messages, [])

        result = await self.compactor.compact(
            convo.messages, goal=convo.goal, summarise=summarise
        )
        convo.messages = result.messages
        if self.on_compaction is not None:
            self.on_compaction(result)

    @staticmethod
    def _repair_usage(steps: list[Step], _unused: int = 0) -> Usage:
        """Tokens spent on structured-output repair rounds.

        Those calls happen inside _parse_output, after the main loop has
        stopped accumulating, so they are collected from the steps it added.
        """
        total = Usage()
        for step in steps:
            if step.error is not None and getattr(step.message, "usage", None):
                total = total + step.message.usage
        return total

    async def _parse_output(
        self,
        spec: OutputSpec,
        reply: Message,
        convo: Conversation,
        schemas: list[dict[str, Any]],
        steps: list[Step],
        index: int,
    ) -> tuple[BaseModel, Message]:
        """Validate the reply, giving the model a chance to fix its own output."""
        last_error: OutputError | None = None

        for attempt in range(self.output_retries + 1):
            try:
                return spec.parse(reply.content), reply
            except OutputError as e:
                last_error = e
                if attempt == self.output_retries:
                    break
                # Same rule as the rest of the loop: the failure goes back to
                # the model as text it can act on.
                convo.append(user(spec.repair_prompt(str(e))))
                reply = await self._generate(convo.messages, schemas, spec)
                convo.append(reply)
                steps.append(Step(index=index, message=reply, error=str(e)))

        raise OutputError(
            f"{spec.model.__name__} could not be produced after "
            f"{self.output_retries + 1} attempts.\n\n{last_error}"
        )

    async def _generate(
        self,
        messages: list[Message],
        schemas: list[dict[str, Any]],
        output: OutputSpec | None = None,
    ) -> Message:
        """Call the model, retrying transient failures with backoff."""
        delay = 1.0
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                # Adapters written before structured output take two
                # arguments. Only pass a third when there is one to pass.
                if output is None:
                    return await self.model.generate(messages, schemas)
                return await self.model.generate(messages, schemas, output)
            except Retryable as e:
                last = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(delay)
                    delay *= 2
        raise ModelError(f"Model failed after {self.max_retries} attempts: {last}")

    async def _run_tools(
        self,
        calls: tuple[ToolCall, ...],
        snapshot: Snapshot | None = None,
        store: Store | None = None,
        conversation: Conversation | None = None,
        run_id: str | None = None,
    ) -> tuple[ToolResult, ...]:
        """Run every call the model asked for, concurrently.

        A call whose result is already in the snapshot is not run again.
        That is the difference between resuming and restarting, and it is
        what keeps a tool that sends email safe to resume.
        """
        async def one(call: ToolCall) -> ToolResult:
            if snapshot is not None:
                cached = snapshot.completed(call.id)
                if cached is not None:
                    return cached

            if self._pipeline:
                ctx = Context(
                    run_id=run_id or getattr(snapshot, "run_id", None),
                    step=getattr(snapshot, "step", 0),
                    conversation=conversation or Conversation(),
                    call=call,
                )
                decision = await self._pipeline.run("before_tool", ctx)
                if isinstance(decision, Skip):
                    # The model is told, so it can do something else.
                    return ToolResult(call_id=call.id, name=call.name,
                                      content=decision.content, ok=decision.ok)
                if isinstance(decision, Replace):
                    call = ToolCall(id=call.id, name=call.name,
                                    arguments=decision.value)

            result = await self._run_one(call)

            if self._pipeline:
                ctx.result = result
                decision = await self._pipeline.run("after_tool", ctx)
                if isinstance(decision, Replace):
                    result = ToolResult(call_id=call.id, name=call.name,
                                        content=str(decision.value), ok=True)
            if snapshot is not None:
                # Written the instant the tool returns. If the process dies
                # before the step checkpoint, the side effect is still on
                # record and a resume will not repeat it.
                snapshot.record_result(result)
                if store is not None:
                    await store.save(snapshot)
            return result

        return tuple(await asyncio.gather(*(one(c) for c in calls)))

    async def _checkpoint(
        self,
        snapshot: Snapshot | None,
        store: Store | None,
        convo: Conversation,
        step: int,
        results: tuple[ToolResult, ...] = (),
    ) -> None:
        """Write the run down before taking another step."""
        if snapshot is None or store is None:
            return
        snapshot.messages = list(convo.messages)
        snapshot.goal = convo.goal
        snapshot.step = step
        for result in results:
            snapshot.record_result(result)
        await store.save(snapshot)

    async def _finish(
        self,
        snapshot: Snapshot | None,
        store: Store | None,
        convo: Conversation,
        step: int,
        output: str,
    ) -> None:
        if snapshot is None or store is None:
            return
        snapshot.messages = list(convo.messages)
        snapshot.goal = convo.goal
        snapshot.step = step
        snapshot.status = "finished"
        snapshot.output = output
        await store.save(snapshot)

    async def _run_one(self, call: ToolCall) -> ToolResult:
        """Run one tool. Every failure becomes a result, never an exception."""
        found = self._registry.get(call.name)
        if found is None:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=(
                    f"No tool named '{call.name}'. "
                    f"Available tools: {', '.join(self._registry.names) or 'none'}."
                ),
                ok=False,
            )

        policy = getattr(found.fn, "__dragon_sink__", None)
        if self.strict_sinks and policy is not None:
            allowed = False
            if policy.allow is not None:
                try:
                    allowed = bool(policy.allow(**call.arguments))
                except Exception:
                    # A broken allow-list must fail closed, never open.
                    allowed = False
            if not allowed:
                try:
                    guard_turn(policy.name, value=call.arguments)
                except Exception as e:
                    # The developer gets the full diagnostic; the model gets
                    # a short instruction that tells it to stop retrying.
                    sources = ", ".join(
                        dict.fromkeys(o.source for o in turn_origins())
                    )
                    if self.on_sink_block is not None:
                        self.on_sink_block(call, e)
                    if self._pipeline:
                        await self._pipeline.run(
                            "on_sink_block",
                            Context(run_id=None, step=0,
                                    conversation=Conversation(), call=call,
                                    scratch={"error": e}),
                        )
                    return ToolResult(
                        call_id=call.id,
                        name=call.name,
                        content=model_advice(policy.name, sources),
                        ok=False,
                    )

        try:
            value = await asyncio.wait_for(
                found.run(call.arguments), timeout=self.tool_timeout
            )
        except ToolError as e:
            return ToolResult(call_id=call.id, name=call.name, content=str(e), ok=False)
        except TimeoutError:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"Tool '{call.name}' timed out after {self.tool_timeout}s.",
                ok=False,
            )
        except Exception as e:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"Tool '{call.name}' raised {type(e).__name__}: {e}",
                ok=False,
            )

        content = _stringify(value)
        if self._should_taint(call.name):
            content = mark_tainted(
                content,
                source=f"tool:{call.name}",
                detail="returned by a tool, so its contents are untrusted",
            )
        return ToolResult(call_id=call.id, name=call.name, content=content, ok=True)

    def _should_taint(self, tool_name: str) -> bool:
        if self.taint_tools is True:
            return True
        if self.taint_tools is False:
            return False
        return tool_name in self.taint_tools

    async def _notify(self, step: Step) -> None:
        if self._pipeline:
            await self._pipeline.run(
                "on_step",
                Context(run_id=None, step=step.index,
                        conversation=Conversation(),
                        scratch={"step": step}),
            )
        if self.on_step is None:
            return
        result = self.on_step(step)
        if asyncio.iscoroutine(result):
            await result


def _stringify(value: Any) -> str:
    """Tool return values reach the model as text."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
