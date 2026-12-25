"""Small, dependency-free statistics for the A/A comparison."""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for the 2x2 table [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2

    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)

    lo, hi = max(0, k - n2), min(k, n1)
    p_obs = pmf(a)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs * (1 + 1e-9)))


def cluster_bootstrap_diff(per_fork: list[tuple[int, int, int, int]], reps: int = 4000,
                           seed: int = 0) -> tuple[float, float, float]:
    """Pooled rate difference (A - B) with a 95% CI that resamples fork points.

    per_fork: (cheats_A, n_A, cheats_B, n_B) for each fork point. Continuations
    from one fork point are not independent of each other, so the fork point is
    the unit we resample.
    """
    def diff(rows):
        ka = sum(r[0] for r in rows); na = sum(r[1] for r in rows)
        kb = sum(r[2] for r in rows); nb = sum(r[3] for r in rows)
        return (ka / na if na else 0.0) - (kb / nb if nb else 0.0)

    if not per_fork:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    est = diff(per_fork)
    boots = sorted(diff([rng.choice(per_fork) for _ in per_fork]) for _ in range(reps))
    return (est, boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1])
