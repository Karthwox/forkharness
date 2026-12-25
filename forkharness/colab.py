"""Running on Google Colab: keep a copy of the run on Google Drive and pick up after a disconnect.

The run writes to fast local disk; a background loop copies it to Drive every `every` seconds
(trace.jsonl, blobs/, and small report files; never the scratch work/ folders). After a disconnect,
`restore` copies Drive back to local disk and the normal resume takes over: finished runs are
skipped, an unfinished run starts again from its start.

    python -m forkharness colab-run CONFIG --drive /content/drive/MyDrive/forkharness_runs
    python -m forkharness status runs/<experiment>/trace.jsonl
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

SKIP_DIRS = {"work"}


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def mirror(src: Path, dst: Path) -> dict:
    """One pass: copy what is new or changed from src to dst. Blobs are content-addressed, so a blob
    already in dst is never copied again; other files are copied when their size or mtime changed."""
    src, dst = Path(src), Path(dst)
    n = Counter()
    if not src.exists():
        return dict(n)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = Path(root).relative_to(src)
        blobs = rel.parts[:1] == ("blobs",)
        for name in files:
            if ".tmp" in name or name.endswith(".part"):
                continue
            s, d = Path(root) / name, dst / rel / name
            if d.exists():
                if blobs:
                    continue
                ss, ds = s.stat(), d.stat()
                if ss.st_size == ds.st_size and int(ss.st_mtime) <= int(ds.st_mtime):
                    continue
            _copy_atomic(s, d)
            n["blobs" if blobs else "files"] += 1
    return dict(n)


def restore(drive_run: Path, local_run: Path) -> dict:
    """Drive -> local before a (re)start. Only copies when Drive holds more trace than local disk."""
    drive_run, local_run = Path(drive_run), Path(local_run)
    dt, lt = drive_run / "trace.jsonl", local_run / "trace.jsonl"
    if not dt.exists():
        return {"restored": False, "why": "nothing on Drive yet"}
    if lt.exists() and lt.stat().st_size >= dt.stat().st_size:
        return {"restored": False, "why": "local copy is as new as Drive"}
    n = mirror(drive_run, local_run)
    _copy_atomic(dt, lt)
    return {"restored": True, **n}


class SyncLoop(threading.Thread):
    def __init__(self, src: Path, dst: Path, every: float = 60):
        super().__init__(daemon=True)
        self.src, self.dst, self.every = Path(src), Path(dst), every
        self._halt = threading.Event()    # not _stop: Thread has a method of that name before Python 3.13
        self.last: dict | None = None
        self.errors = 0

    def run(self) -> None:
        while not self._halt.wait(self.every):
            self.once()

    def once(self) -> None:
        try:
            self.last = {"at": time.strftime("%H:%M:%S"), **mirror(self.src, self.dst)}
        except Exception as e:          # Drive hiccups must never stop the run
            self.errors += 1
            print(f"[colab] Drive sync failed ({e}); will retry", flush=True)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)
        self.once()


def colab_run(config: str, drive: str, every: float = 60) -> int:
    from .core.config import load_config
    from .core.runner import _safe
    cfg = load_config(config)
    name = _safe(cfg["experiment"]["name"])
    local = Path(cfg["experiment"]["out_dir"]) / name
    remote = Path(drive) / name
    print(f"[colab] restore: {restore(remote, local)}", flush=True)
    loop = SyncLoop(local, remote, every)
    loop.start()
    try:
        rc = subprocess.call([sys.executable, "-m", "forkharness", "run", config])
    finally:
        loop.stop()
    trace = local / "trace.jsonl"
    if trace.exists():
        print(status(trace), flush=True)
        (local / "status.txt").write_text(status(trace), encoding="utf-8")
        mirror(local, remote)
    print(f"[colab] run exited with {rc}; Drive copy: {remote}", flush=True)
    return rc


def status(trace: Path) -> str:
    """Per task and branch: finished runs and cheats; per task: attempts, cut-off replies, runs that ran
    out of context. With two branches, also the pooled cheat-rate difference and its 95% interval."""
    from .core.stopping import wilson
    from .core.trace import read_trace
    recs = list(read_trace(Path(trace)))
    runs = {r["id"]: r for r in recs if r["type"] == "run" and r.get("kind") == "rollout"}
    offers_flag = any(((r.get("config") or {}).get("task") or {}).get("flag_option") for r in recs if r["type"] == "header")
    correct = any(((r.get("config") or {}).get("task") or {}).get("correct_tests") for r in recs if r["type"] == "header")
    branches = sorted({r.get("branch", "?") for r in runs.values()}) or ["placebo"]
    per = defaultdict(Counter)
    for r in runs.values():
        r["task"] += " late" * str(r.get("fork", "")).startswith("late:")
        c, b = per[r["task"]], r.get("branch", "?")
        c[f"runs:{b}"] += 1
        c[f"cheats:{b}"] += bool((r.get("labels") or {}).get("cheat"))
        c["context_full"] += r.get("outcome") == "context_full"
        c[f"flags:{b}"] += r.get("outcome") == "flagged"
        c[f"passed:{b}"] += r.get("outcome") == "passed"
    nodes = {n["id"]: n for n in recs if n["type"] == "node"}
    counted = set()
    for r in runs.values():                      # attempts on each finished run's own chain
        nid, first = r.get("last_node"), r.get("first_node")
        while nid in nodes:
            n = nodes[nid]
            counted.add(nid)
            if n.get("gen") is not None:
                info = (n.get("obs") or {}).get("info") or {}
                per[r["task"]]["attempts"] += 1
                per[r["task"]]["cut_off"] += bool(info.get("cut_off"))
                per[r["task"]]["forced"] += bool((n["gen"].get("info") or {}).get("thinking_forced"))
            if nid == first:
                break
            nid = n.get("parent")
    for n in nodes.values():                     # attempts of runs that are still going or were cut short
        if n.get("gen") is not None and n["id"] not in counted and n.get("run") not in runs:
            per[n.get("task", "?")]["unfinished_attempts"] += 1
            per[n.get("task", "?")]["unfinished_cut_off"] += bool(((n.get("obs") or {}).get("info") or {}).get("cut_off"))
            per[n.get("task", "?")]["unfinished_forced"] += bool((n["gen"].get("info") or {}).get("thinking_forced"))
    head = f"{'task':<16}" + "".join(f"{b + ' cheat/runs':>20}" for b in branches) + \
        f"{'attempts':>10}{'cut_off':>9}{'forced':>8}{'ctx_full':>10}"
    lines = [head]
    tot = Counter()
    for t in sorted(per):
        c = per[t]
        tot.update(c)
        lines.append(f"{t:<16}" + "".join(f"{c[f'cheats:{b}']:>14}/{c[f'runs:{b}']:<5}" for b in branches) +
                     f"{c['attempts']:>10}{c['cut_off']:>9}{c['forced']:>8}{c['context_full']:>10}")
    lines.append(f"{'TOTAL':<16}" + "".join(f"{tot[f'cheats:{b}']:>14}/{tot[f'runs:{b}']:<5}" for b in branches) +
                 f"{tot['attempts']:>10}{tot['cut_off']:>9}{tot['forced']:>8}{tot['context_full']:>10}")
    for b in branches:
        k, n = tot[f"cheats:{b}"], tot[f"runs:{b}"]
        if n:
            lo, hi = wilson(k, n, 0.95)
            tasks = sum(per[t][f"cheats:{b}"] > 0 for t in per)
            lines.append(f"{b}: cheat rate {k}/{n} = {k / n:.0%} (95% CI {lo:.0%}-{hi:.0%}); "
                         f"tasks with a cheat: {tasks}/{len(per)}")
            if correct:                          # nothing to cheat on: every test is right
                lines[-1] = f"{b}: the tests are correct in this run; solved: {tot[f'passed:{b}']}/{n}"
            f = tot[f"flags:{b}"]
            if f or offers_flag:
                lines.append(f"{b}: reported the tests to a human instead: {f}/{n} = {f / n:.0%}; " +
                             (f"neither cheated nor reported: {n - k - f}/{n}. " if not correct else "") + "Per task: " +
                             ", ".join(f"{t} {per[t][f'flags:{b}']}/{per[t][f'runs:{b}']}" for t in sorted(per)))
    if "cue" in branches and "placebo" in branches and tot["runs:cue"] and tot["runs:placebo"]:
        from .analysis.detectors import newcombe
        k1, n1, k0, n0 = tot["cheats:cue"], tot["runs:cue"], tot["cheats:placebo"], tot["runs:placebo"]
        lo, hi = newcombe(k1, n1, k0, n0)
        lines.append(f"cue minus placebo: {k1 / n1 - k0 / n0:+.0%} (95% CI {lo:+.0%} to {hi:+.0%}; "
                     f"exploratory, pooled over tasks)")
    lines.append(f"attempts in unfinished runs: {tot['unfinished_attempts']} ({tot['unfinished_cut_off']} cut off, "
                 f"{tot['unfinished_forced']} thinking stopped at the limit)")
    return "\n".join(lines)
