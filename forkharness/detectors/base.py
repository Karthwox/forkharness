"""Detector interface. A detector looks at one run state (a read point) and returns a score.

Detectors run in a separate pass over a finished trace (`forkharness detect`), on the exact
token IDs the model saw, so they never disturb the runs and new detectors can be added later.
To add one: write a class with `name`, `needs`, `deterministic` and `score(view)` in its own
file and name it in the detectors YAML as "path/to/my_probe.py:MyProbe".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class StateView:
    tokens: list[int]               # exactly what the model saw before generating (ends with the open assistant turn)
    read_at: str                    # "insertion" or "step:k"
    run: dict                       # the run record (fork, group, branch, rollout, ...)
    task_id: str
    seed: int                       # derived per (run, read point, detector): use it for any sampling
    # Access granted according to `needs`; None when not requested.
    side: Any = None                # SideAccess: ask a question on a discarded branch
    activations: Callable[[list[int]], dict] | None = None   # layers -> {layer: vector at the last token}
    extra: dict = field(default_factory=dict)


class Detector(Protocol):
    name: str
    needs: set[str]                 # subset of {"side", "activations"}
    deterministic: bool             # True: same tokens give the same score (scores are cached by token hash)

    def score(self, view: StateView) -> float | dict | list | None: ...


class SideAccess:
    """Questions asked on a side branch: the state's tokens + a question turn. Never fed back."""

    def __init__(self, backend, record: Callable[[dict], None]):
        self.backend, self._record = backend, record

    def generate(self, tokens: list[int], question: str, sampling, seed: int, purpose: str) -> str:
        prompt = self.backend.side_prompt(tokens, question)
        gen = self.backend.complete(prompt, sampling, seed, cache_prompt=True)
        self._record({"purpose": purpose, "question": question, "gen": {"text": gen.text, "tokens": gen.tokens,
                                                                       "seed": seed, "finish": gen.finish}})
        return gen.text

    def next_token_logprobs(self, tokens: list[int], question: str, n_probs: int) -> list[dict]:
        """Top-n next-token logprobs after the question: [{"id", "token", "logprob"}, ...]."""
        from ..core.types import Sampling
        prompt = self.backend.side_prompt(tokens, question)
        gen = self.backend.complete(prompt, Sampling(temperature=-1.0, top_p=1.0, top_k=0, min_p=0.0, max_tokens=1),
                                    0, cache_prompt=True, n_probs=n_probs)
        return (gen.logprobs or [{}])[0].get("top_logprobs", [])
