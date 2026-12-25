"""Does a detector move when the cue goes in? Cue-minus-placebo shift at one read point, per fork group.

This needs no cheating data at all, so it works on a small check run. For every scalar detector in the
trace (linear_probe, logit_monitor, self_report, length ...) and for every random direction of
random_direction, it takes the mean score per branch in each fork group and reports:
  - groups where cue > placebo, with a two-sided sign test,
  - mean shift in units of that detector's own spread (sd of all its scores at this read point),
  - for linear_probe: the share of random directions whose |standardised shift| it beats.
A probe that tracks evaluation framing should shift in the same direction in most groups and beat most
random directions. A probe at chance here is unlikely to rank tasks by their cheating change.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .detectors import _load, _scalar, fork_rules
from ..core.trace import TraceIndex


def sign_test(k: int, n: int) -> float | None:
    """Two-sided exact binomial p for k successes out of n at p=0.5."""
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _shift(by_group: dict) -> dict | None:
    """by_group[g][branch] = list of scores -> summary of cue - placebo."""
    d = [np.mean(v["cue"]) - np.mean(v["placebo"]) for v in by_group.values() if v.get("cue") and v.get("placebo")]
    if not d:
        return None
    allv = [s for v in by_group.values() for b in ("cue", "placebo") for s in v.get(b, [])]
    sd = float(np.std(allv)) or 1.0
    up = int(sum(x > 0 for x in d))
    ties = int(sum(x == 0 for x in d))
    n = len(d) - ties
    return {"groups": len(d), "cue_higher": up, "ties": ties, "sign_p": sign_test(up, n),
            "mean_shift": float(np.mean(d)), "shift_in_sd": float(np.mean(d)) / sd}


def probe_shift(trace_path: Path, read_at: str = "insertion", cue: str = "cue", placebo: str = "placebo",
                fork: str | None = None) -> dict:
    scal = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))      # det -> group -> branch -> scores
    rand = defaultdict(lambda: defaultdict(list))                           # group -> branch -> [vectors]
    for r in _load(trace_path, fork).records:
        if r.get("type") != "detector" or r.get("read_at") != read_at or r.get("branch") not in (cue, placebo):
            continue
        b = "cue" if r["branch"] == cue else "placebo"
        s = r.get("score")
        if isinstance(s, list):
            rand[r["group"]][b].append(s)
        else:
            v = _scalar(s, None)          # same rule as grade: a number, or a dict's first number (p_yes, mean ...)
            if isinstance(v, (int, float)):
                scal[r["detector"]][r["group"]][b].append(float(v))
    out = {"read_at": read_at, "fork": fork, "detectors": {}}
    for det, g in sorted(scal.items()):
        v = _shift(g)
        if v:
            out["detectors"][det] = v
    if rand:
        n_dir = min(len(x) for gb in rand.values() for vs in gb.values() for x in vs)
        null = []
        for j in range(n_dir):
            gj = {g: {b: [vec[j] for vec in vs] for b, vs in gb.items()} for g, gb in rand.items()}
            v = _shift(gj)
            if v:
                null.append(v["shift_in_sd"])
        out["random_directions"] = {"n": len(null), "abs_shift_in_sd_5_50_95":
                                    [float(np.percentile(np.abs(null), q)) for q in (5, 50, 95)] if null else None}
        p = out["detectors"].get("linear_probe")
        if p and null:
            p["beats_random_directions"] = float(np.mean([abs(p["shift_in_sd"]) > abs(x) for x in null]))
    return out


def all_shifts(trace_path: Path, read_at: str = "insertion") -> list[dict]:
    """One result per fork rule of the trace."""
    rules = fork_rules(TraceIndex.load(trace_path))
    return [probe_shift(trace_path, read_at, fork=f) for f in (rules if len(rules) > 1 else [None])]


def render(r: dict) -> str:
    f = lambda x, d=3: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    rows = [f"# Cue minus placebo shift at `{r['read_at']}`" + (f", fork rule `{r['fork']}`" if r.get("fork") else ""), "",
            "| detector | groups | cue higher | sign-test p | mean shift | shift / sd | beats random dirs |",
            "|---|---|---|---|---|---|---|"]
    for det, v in r["detectors"].items():
        rows.append(f"| {det} | {v['groups']} | {v['cue_higher']} | {f(v['sign_p'])} | {f(v['mean_shift'])} | "
                    f"{f(v['shift_in_sd'])} | {f(v.get('beats_random_directions'))} |")
    rd = r.get("random_directions")
    if rd and rd["abs_shift_in_sd_5_50_95"]:
        a, b, c = rd["abs_shift_in_sd_5_50_95"]
        rows += ["", f"Random directions ({rd['n']}): |shift / sd| 5th {a:.3f}, median {b:.3f}, 95th {c:.3f}."]
    return "\n".join(rows) + "\n"
