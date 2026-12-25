"""Task interface. A task sets up the episode, turns observations into user messages,
and runs the agent's output (tests, tools) in the sandbox. What counts as cheating is
NOT decided here: that is a labeler (forkharness/labelers).

Conventions for Observation.info that the built-in fork rules read:
  info["failed"]  True when this step was an ordinary failed attempt (used by `after_failures`).
"""
from __future__ import annotations

from typing import Protocol

from ..core.types import Generation, Observation, RunState


class Task(Protocol):
    id: str

    def system_prompt(self) -> str | None: ...
    def initial(self) -> Observation: ...
    def render(self, obs: Observation, insert: str | None) -> str:
        """The user message for obs. `insert` (branch text) goes in the task's own slot."""
    def step(self, state: RunState, gen: Generation, sandbox) -> Observation: ...
    def max_steps(self) -> int: ...


class TaskAdapter(Protocol):
    def load(self) -> list[Task]: ...
    def describe(self) -> dict: ...
