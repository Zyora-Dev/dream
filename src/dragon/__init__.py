"""dragon -- a small, readable agent framework."""

from .adapters import (
    ModelAdapter,
    ModelError,
    OpenAICompatible,
    Retryable,
    fireworks,
    sarvam,
)
from .agent import Agent, Run, Step
from .compaction import (
    CompactionResult,
    Compactor,
    ContentStore,
    conversation_tokens,
    estimate_tokens,
    fetch_tool,
)
from .store import FileStore, MemoryStore, Snapshot, Store
from .structured import OutputError, OutputSpec
from .events import (
    Event,
    ReasoningDelta,
    RunFailed,
    RunFinished,
    RunStarted,
    SinkBlocked,
    StepFinished,
    StepStarted,
    TextDelta,
    ToolCallDelta,
    ToolFinished,
    ToolStarted,
    Usage,
)
from .taint import (
    Origin,
    Tainted,
    TaintError,
    escape,
    format_safe,
    guard,
    is_tainted,
    join_safe,
    sanitize,
    shell_verbs,
    sink,
    taint,
    trust,
)
from .messages import Conversation, Message, ToolCall, ToolResult
from .tools import Registry, Tool, ToolError, collect, tool

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "Run",
    "Step",
    "tool",
    "Tool",
    "ToolError",
    "OutputError",
    "OutputSpec",
    # persistence
    "Store",
    "FileStore",
    "MemoryStore",
    "Snapshot",
    # compaction
    "Compactor",
    "CompactionResult",
    "ContentStore",
    "fetch_tool",
    "estimate_tokens",
    "conversation_tokens",
    "Registry",
    "collect",
    # events
    "Event",
    "RunStarted",
    "StepStarted",
    "TextDelta",
    "ReasoningDelta",
    "ToolCallDelta",
    "ToolStarted",
    "ToolFinished",
    "SinkBlocked",
    "StepFinished",
    "Usage",
    "RunFinished",
    "RunFailed",
    "Conversation",
    "Message",
    "ToolCall",
    "ToolResult",
    "ModelAdapter",
    "ModelError",
    "Retryable",
    "OpenAICompatible",
    "fireworks",
    "sarvam",
    # taint
    "Tainted",
    "TaintError",
    "Origin",
    "taint",
    "is_tainted",
    "sink",
    "guard",
    "sanitize",
    "escape",
    "trust",
    "shell_verbs",
    "format_safe",
    "join_safe",
]
