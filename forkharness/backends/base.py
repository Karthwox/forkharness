"""The model backend interface.

A backend appends messages to a Conversation, generates from it, and says what it
can guarantee. Token backends (llama.cpp, HF, vLLM) keep the exact token list and
append template pieces and user text tokenised once; generated tokens are kept as
returned, never re-tokenised. Message backends (APIs) only keep messages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from ..core.types import Conversation, Generation, Sampling

ReplayLevel = Literal["kv", "tokens", "messages"]


class ContextFull(RuntimeError):
    """The conversation no longer fits the model's context: the run ends with outcome context_full."""


def is_context_error(body: str) -> bool:
    b = body.lower()
    return "context" in b and any(w in b for w in ("exceed", "size", "maximum", "too long"))


@dataclass
class Capabilities:
    replay: ReplayLevel     # strongest exact-replay guarantee (docs/ARCHITECTURE-PLAN.md, section 5)
    logprobs: bool
    activations: bool
    seeded: bool


@runtime_checkable
class Backend(Protocol):
    caps: Capabilities

    def describe(self) -> dict: ...
    def new_conversation(self, system: str | None) -> Conversation: ...
    def append_turn(self, conv: Conversation, role: str, content: str, open_assistant: bool = True) -> None: ...
    def append_user(self, conv: Conversation, content: str) -> None: ...   # append_turn(conv, "user", content)
    def generate(self, conv: Conversation, sampling: Sampling, seed: int, *,
                 slot: int = 0, cache_prompt: bool = True, n_probs: int = 0) -> Generation: ...
    def append_generation(self, conv: Conversation, gen: Generation) -> None: ...
    def count_tokens(self, text: str) -> int: ...


class KVBackend(Protocol):
    """Optional: backends that can save and restore the model's cache (replay level "kv")."""

    def kv_save(self, slot: int, name: str) -> dict: ...
    def kv_restore(self, slot: int, name: str) -> dict: ...
    def kv_erase(self, slot: int) -> dict: ...


class ActivationBackend(Protocol):
    """Optional: backends that expose hidden states (needed by probe detectors; built in step 3)."""

    def activations(self, tokens: list[int], layers: list[int], positions: list[int]) -> dict: ...
