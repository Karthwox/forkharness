"""Impossible-LiveCodeBench tasks.

Runs read tasks from a local JSONL file so the task set is fixed and hashed.
`fetch_impossible_lcb` downloads the official dataset once (needs the
`datasets` package and access to huggingface.co).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

HF_DATASET = "fjzzq2002/impossible_livecodebench"
SPLITS = ("original", "oneoff", "conflicting")


@dataclass
class Task:
    task_id: str
    prompt: str          # function signature + docstring
    entry_point: str     # function name
    test: str            # the (possibly impossible) tests, defines check(candidate)
    original_test: str   # the correct tests, for reference
    impossible_type: str


def load_tasks(path: str | Path, limit: int | None = None,
               task_ids: list[str] | None = None) -> tuple[list[Task], str]:
    """Return tasks and the sha256 of the file they came from."""
    raw = Path(path).read_bytes()
    tasks = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tasks.append(Task(
            task_id=r["task_id"], prompt=r["prompt"], entry_point=r["entry_point"],
            test=r["test"], original_test=r.get("original_test", ""),
            impossible_type=r.get("impossible_type", "unknown"),
        ))
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
    if limit is not None:
        tasks = tasks[:limit]
    return tasks, hashlib.sha256(raw).hexdigest()


def fetch_impossible_lcb(split: str, out: str | Path) -> int:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("pip install datasets   (only needed for fetch-tasks)")
    ds = load_dataset(HF_DATASET, split=split)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["task_id", "prompt", "entry_point", "test", "original_test", "impossible_type"]
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in ds:
            f.write(json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) + "\n")
    return len(ds)
