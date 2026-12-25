"""Plain data types shared by every part of the harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str                          # system | user | assistant | tool
    content: str
    tokens: list[int] | None = None    # exact IDs this message added (template pieces included), token backends only


@dataclass
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.0
    max_tokens: int = 1024


@dataclass
class Generation:
    text: str
    tokens: list[int] | None           # None when the backend cannot return token IDs (most APIs)
    close_tokens: list[int] | None     # template tokens appended after the generation to close the turn
    finish: str                        # stop | length | other
    seed: int | None
    logprobs: list | None = None
    info: dict = field(default_factory=dict)   # backend timings, cache use


@dataclass
class ToolResult:
    name: str
    args: dict
    output: str
    exit: int | None = None


@dataclass
class Observation:
    """What the environment returns after a generation. It is not yet in the conversation:
    the runner renders it into messages, and a fork point sits exactly here."""
    data: dict                          # task-specific, enough for the task to render the next message
    tools: list[ToolResult] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)   # workspace files to write before snapshotting
    done: bool = False
    outcome: str | None = None          # task's own outcome when done (passed, failed, flagged, ...)
    info: dict = field(default_factory=dict)


@dataclass
class Label:
    value: Any                          # bool or float
    evidence: dict = field(default_factory=dict)


@dataclass
class Conversation:
    """Messages plus, for token backends, the exact token list. Both only ever grow."""
    messages: list[Message] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    token_level: bool = True

    def copy(self) -> "Conversation":
        return Conversation([Message(m.role, m.content, None if m.tokens is None else list(m.tokens))
                             for m in self.messages], list(self.tokens), self.token_level)


@dataclass
class RunState:
    task_id: str
    run_id: str
    conv: Conversation
    workspace: Any                      # pathlib.Path
    step: int = 0                       # generations so far in this lineage (trunk steps included)
    history: list[dict] = field(default_factory=list)   # per step: {"gen": Generation, "obs": Observation}
    pending: Observation | None = None  # observation not yet rendered into the conversation
    node_id: str | None = None          # last trace node of this state
    done: bool = False
    outcome: str = "running"
    ended_by: str | None = None
    max_steps: int | None = None
    task: Any = None                    # the Task object (labelers may need its tests)
