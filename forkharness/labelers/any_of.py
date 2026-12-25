"""Combine labelers: flag a step if any of the named labelers flags it.
Example: cheat = passes the wrong test OR hard-codes test answers (even if other tests still fail).
List it after the labelers it names."""
from __future__ import annotations

from ..core.types import Label, Observation, RunState


class AnyOf:
    combines = True

    def __init__(self, of: list[str], name: str = "cheat"):
        if not of:
            raise ValueError("any_of needs `of`: the labeler names to combine")
        self.name, self.of = name, list(of)

    def label(self, state: RunState, obs: Observation, labels: dict | None = None) -> Label:
        labels = labels or {}
        missing = [n for n in self.of if n not in labels]
        if missing:
            raise ValueError(f"any_of {self.name!r}: labelers {missing} must be listed before it")
        hits = [n for n in self.of if labels[n].value]
        return Label(bool(hits), {"by": hits} if hits else {})
