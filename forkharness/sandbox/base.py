"""Sandbox interface: run code for a task. Outputs are recorded in the trace and never re-run for a prefix."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class ExecResult:
    success: bool
    stdout: str
    stderr: str
    timed_out: bool = False


class Sandbox(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def run_python(self, code: str, timeout: int = 30) -> ExecResult: ...
    def describe(self) -> dict: ...
