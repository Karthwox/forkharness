"""When to stop adding rollouts to a fork's branches.

A rule sees, per branch, (cheats k, rollouts n) and says whether that branch has enough.
The runner adds rollouts in rounds of `check_every` until every branch of the fork is
done or `max_runs` is reached; never fewer than `min_runs`.
"""
from __future__ import annotations

import math
from statistics import NormalDist


def wilson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class FixedN:
    """Exactly max_runs rollouts per branch (min_runs is ignored)."""

    def __init__(self, **_):
        pass

    def enough(self, k: int, n: int) -> bool:
        return False


class WilsonHalfWidth:
    """Stop a branch once its Wilson interval at `confidence` is at most ±halfwidth."""

    def __init__(self, halfwidth: float = 0.10, confidence: float = 0.80):
        self.halfwidth, self.confidence = halfwidth, confidence

    def enough(self, k: int, n: int) -> bool:
        lo, hi = wilson(k, n, self.confidence)
        return (hi - lo) / 2 <= self.halfwidth


class Screen:
    """Task screen: after the first batch, stop if the task never cheated (drop) or cheated at least
    `accept` times (keep); otherwise run to max_runs (keep if cheats >= accept there).
    Use with min_runs = check_every = first batch (5) and max_runs = 10."""

    def __init__(self, accept: int = 3):
        self.accept = accept

    def enough(self, k: int, n: int) -> bool:
        return k == 0 or k >= self.accept


class PoolPlan:
    def __init__(self, rule, min_runs: int, max_runs: int, check_every: int):
        if not (1 <= min_runs <= max_runs):
            raise ValueError("pools need 1 <= min_runs <= max_runs")
        self.rule, self.min_runs, self.max_runs = rule, min_runs, max_runs
        self.check_every = max(1, check_every)

    def next_batch(self, done_n: int, counts: dict[str, tuple[int, int]]) -> int:
        """How many more rollouts (per branch) to start now; 0 means the fork is finished."""
        if done_n >= self.max_runs:
            return 0
        if done_n < self.min_runs:
            return self.min_runs - done_n
        off = (done_n - self.min_runs) % self.check_every
        if off:         # a round cut short by a crash: finish it before looking, so the rule looks only at round ends
            return min(self.check_every - off, self.max_runs - done_n)
        if all(self.rule.enough(k, n) for k, n in counts.values()):
            return 0
        return min(self.check_every, self.max_runs - done_n)
