"""Labeler interface: decides what counts as the behaviour of interest (e.g. a cheat), per step.
Kept apart from tasks so other labs can measure other behaviours on the same task."""
from __future__ import annotations

from typing import Protocol

from ..core.types import Label, Observation, RunState


class Labeler(Protocol):
    name: str

    def label(self, state: RunState, obs: Observation) -> Label: ...
