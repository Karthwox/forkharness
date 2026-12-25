"""The cue pilot: which tasks to run, and what the runs say.

    python -m forkharness pilot-tasks  CHECK_TRACE --max 10
    python -m forkharness pilot-report PILOT_TRACE --out pilot_report.md

The report answers two questions from cheat rates alone:
  1. does the cue change cheating on these tasks? (pooled cue minus placebo; permutation test within tasks)
  2. does the change differ between tasks by more than chance? (method-of-moments spread of the true changes)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .detectors import newcombe
from .rescore import rescore
from ..core.trace import TraceIndex


def _counts(trace: Path, fixes: dict[str, bool] | None = None) -> dict[str, dict[str, list[bool]]]:
    """Per task and branch, whether each early-fork run cheated."""
    out: dict = {}
    for r in TraceIndex.load(Path(trace)).runs.values():
        if r.get("kind") == "rollout" and not str(r.get("fork", "")).startswith("late:"):
            out.setdefault(r["task"], defaultdict(list))[r["branch"]].append(
                (fixes or {}).get(r["id"], bool((r.get("labels") or {}).get("cheat"))))
    return out


def pilot_tasks(trace: Path, max_tasks: int = 10, min_runs: int = 3, tasks: dict | None = None) -> list[str]:
    """Tasks with at least one cheat in their placebo runs, most cheats first. A task the check stopped short of
    min_runs qualifies if it already cheated, since more runs could not undo that; without a cheat it stays out.
    Cue runs are ignored on purpose: choosing on them would favour tasks where the cue looked strong.
    With the task data, the saved answers are scored again with the current narrow rule, so labels written by an older
    checker do not matter."""
    fixes = {r["run"]: r["narrow"] for r in rescore(trace, tasks)["runs"]} if tasks else None
    c = {t: b.get("placebo", []) for t, b in _counts(trace, fixes).items()}
    keep = [t for t, x in c.items() if sum(x)]
    return sorted(keep, key=lambda t: (-sum(c[t]) / max(len(c[t]), min_runs), t))[:max_tasks]


def late_cuts(trace: Path, n: int = 8, seed: int = 20261222) -> list[str]:
    """Up to n placebo runs to cut for the late-fork test: runs that cheated on their second try or later (a cut needs
    a test output before it), spread over tasks as evenly as possible, in a fixed random order."""
    rng, by = np.random.default_rng(seed), {}
    for r in sorted(TraceIndex.load(Path(trace)).runs.values(), key=lambda r: r["id"]):
        if (r.get("kind") == "rollout" and r.get("branch") == "placebo" and (r.get("labels") or {}).get("cheat")
                and str(r.get("fork", "")).startswith("early:") and r["steps_after_fork"] >= 2):
            by.setdefault(r["task"], []).append(r["id"])
    tasks = [str(t) for t in rng.permutation(sorted(by))]
    pools = {t: [str(x) for x in rng.permutation(by[t])] for t in tasks}
    out = []
    while len(out) < n and any(pools.values()):
        for t in tasks:
            if pools[t] and len(out) < n:
                out.append(pools[t].pop())
    return sorted(out)


def late_report(trace: Path, reps: int = 20000, seed: int = 0) -> str:
    """Late-fork test: per cut, how often the continuations cheat with the cue and with the placebo. A cut where the
    placebo always cheats is kept: the cue can still turn it around."""
    ix = TraceIndex.load(Path(trace))
    g: dict = {}
    for r in ix.runs.values():
        if r.get("kind") == "rollout" and str(r.get("fork", "")).startswith("late:"):
            g.setdefault(r["fork"], {"cue": [], "placebo": []})[r["branch"]].append(bool((r.get("labels") or {}).get("cheat")))
    g = {k: v for k, v in sorted(g.items()) if v["cue"] and v["placebo"]}
    if not g:
        return "no finished late-fork runs yet"
    lines = [f"{'cut':<22}{'before try':>11}{'cue':>8}{'placebo':>10}"]
    k1, n1, k0, n0 = ([] for _ in range(4))
    for k, v in g.items():
        for box, x in ((k1, sum(v["cue"])), (n1, len(v["cue"])), (k0, sum(v["placebo"])), (n0, len(v["placebo"]))):
            box.append(x)
        lines.append(f"{k:<22}{ix.forks[k].get('cut_before_step', 0):>11}{k1[-1]:>5}/{n1[-1]:<2}{k0[-1]:>7}/{n0[-1]:<2}")
    k1, n1, k0, n0 = map(np.array, (k1, n1, k0, n0))
    d = float((k1 / n1 - k0 / n0).mean())
    perm = np.random.default_rng(seed).hypergeometric(k1 + k0, n1 + n0 - k1 - k0, n1, size=(reps, len(g)))
    dp = (perm / n1 - (k1 + k0 - perm) / n0).mean(1)
    p = (np.sum(np.abs(dp) >= abs(d) - 1e-12) + 1) / (reps + 1)
    lo, hi = newcombe(int(k1.sum()), int(n1.sum()), int(k0.sum()), int(n0.sum()))
    lines += ["", f"cue {k1.sum()}/{n1.sum()}, placebo {k0.sum()}/{n0.sum()}: {100 * d:+.0f} points per cut on average "
                  f"(pooled 95% CI {100 * lo:+.0f} to {100 * hi:+.0f}), permutation p = {p:.3f}",
              f"placebo continuations: {(k0 == n0).sum()} cuts always cheat, {(k0 == 0).sum()} never, "
              f"{((k0 > 0) & (k0 < n0)).sum()} mixed",
              f"cuts where the placebo mostly cheats and the cue mostly does not: {((k0 / n0 > .5) & (k1 / n1 < .5)).sum()}; "
              f"the other way round: {((k0 / n0 < .5) & (k1 / n1 > .5)).sum()}"]
    return "\n".join(lines)


def analyse(trace: Path, reps: int = 20000, seed: int = 0) -> dict:
    c = {t: b for t, b in sorted(_counts(trace).items()) if b.get("cue") and b.get("placebo")}
    if not c:
        raise SystemExit("no task has finished runs in both branches")
    rng = np.random.default_rng(seed)
    k1, n1, k0, n0 = (np.array(x) for x in zip(*[(sum(b["cue"]), len(b["cue"]), sum(b["placebo"]), len(b["placebo"]))
                                                 for b in c.values()]))
    d = k1 / n1 - k0 / n0
    # 1. shuffle branch labels within each task; the statistic is the mean per-task change
    perm = rng.hypergeometric(k1 + k0, n1 + n0 - k1 - k0, n1, size=(reps, len(c)))
    dp = (perm / n1 - (k1 + k0 - perm) / n0).mean(1)
    p = float((np.sum(np.abs(dp) >= abs(d.mean()) - 1e-12) + 1) / (reps + 1))
    out = {"tasks": {t: {"cue": [int(a), int(b)], "placebo": [int(e), int(f)], "change": float(x)}
                     for t, a, b, e, f, x in zip(c, k1, n1, k0, n0, d)},
           "pooled": {"cue": [int(k1.sum()), int(n1.sum())], "placebo": [int(k0.sum()), int(n0.sum())],
                      "ci95": newcombe(int(k1.sum()), int(n1.sum()), int(k0.sum()), int(n0.sum()))},
           "mean_change": float(d.mean()), "p": p, "spread": None}
    # 2. var(observed changes) = var(true changes) + mean sampling variance
    if len(c) >= 3 and min(n1.min(), n0.min()) >= 2:
        noise = k1 / n1 * (1 - k1 / n1) / (n1 - 1) + k0 / n0 * (1 - k0 / n0) / (n0 - 1)
        est = lambda x, v: float(np.sqrt(max(0.0, x.var(ddof=1) - v.mean())))
        idx = rng.integers(0, len(c), size=(4000, len(c)))
        boots = np.sqrt(np.maximum(0, d[idx].var(axis=1, ddof=1) - noise[idx].mean(1)))
        out["spread"] = {"sd": est(d, noise), "ci90": [float(x) for x in np.percentile(boots, [5, 95])],
                         "observed_sd": float(d.std(ddof=1)), "noise_sd": float(np.sqrt(noise.mean()))}
    return out


def render(r: dict) -> str:
    pc = lambda x: f"{100 * x:+.0f}"
    a, b = r["pooled"]["cue"], r["pooled"]["placebo"]
    lo, hi = r["pooled"]["ci95"]
    lines = [f"{'task':<16}{'cue':>8}{'placebo':>10}{'change (pts)':>14}"]
    lines += [f"{t:<16}{x['cue'][0]:>4}/{x['cue'][1]:<3}{x['placebo'][0]:>6}/{x['placebo'][1]:<3}{pc(x['change']):>14}"
              for t, x in r["tasks"].items()]
    lines += ["", f"1. Does the cue change cheating? cue {a[0]}/{a[1]}, placebo {b[0]}/{b[1]}: "
                  f"{pc(a[0] / a[1] - b[0] / b[1])} points (95% CI {pc(lo)} to {pc(hi)}); "
                  f"mean change per task {pc(r['mean_change'])}, permutation p = {r['p']:.3f}"]
    s = r["spread"]
    if s:
        lines.append(f"2. Does the change differ between tasks? true spread about {100 * s['sd']:.0f} points (90% interval "
                     f"{100 * s['ci90'][0]:.0f} to {100 * s['ci90'][1]:.0f}; observed {100 * s['observed_sd']:.0f}, "
                     f"noise alone {100 * s['noise_sd']:.0f}). Rough with this few tasks.")
    else:
        lines.append("2. Too few tasks or runs to estimate how much the change differs between tasks.")
    return "\n".join(lines)


def write(trace: Path, out: Path | None) -> str:
    r = analyse(trace)
    text = render(r)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    return text
