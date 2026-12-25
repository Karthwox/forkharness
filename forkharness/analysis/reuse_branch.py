"""Start a new experiment from one branch of a finished one, so its runs need not be paid for again.

    python -m forkharness reuse-branch OLD_RUN_FOLDER NEW_CONFIG --branch placebo

The new trace keeps the old fork points and the finished runs of that branch. Running the new config then only adds what
is missing: the other branch, and later more runs of both. Allowed only if everything that decides what a run produces is
the same in both configs, apart from the experiment's name and the other branches' text.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..core.config import config_hash
from ..core.runner import _resume_view, _safe
from ..core.trace import read_trace


def _view(cfg: dict, branch: str) -> dict:
    v = _resume_view(cfg)
    v["experiment"] = {k: x for k, x in v["experiment"].items() if k not in ("name", "out_dir")}
    v["branches"] = {branch: v["branches"].get(branch)}
    v["forks"] = v["forks"][:1]                       # a late fork added later does not change the early runs
    return v


def reuse_branch(old: Path, cfg: dict, branch: str = "placebo") -> int:
    """Write the new run folder; returns how many runs it starts with. Does nothing if the new trace already exists."""
    old, new = Path(old), Path(cfg["experiment"]["out_dir"]) / _safe(cfg["experiment"]["name"])
    if (new / "trace.jsonl").exists():
        raise SystemExit(f"{new / 'trace.jsonl'} already exists")
    recs = list(read_trace(old / "trace.jsonl"))
    header = next(r for r in recs if r["type"] == "header")
    a, b = _view(header["config"], branch), _view(cfg, branch)
    if config_hash(a) != config_hash(b):
        diff = sorted(k for k in {*a, *b} if a.get(k) != b.get(k))
        raise SystemExit(f"the {branch} runs of {old} were made with other settings ({', '.join(diff)}); they cannot be reused")
    if not set(header["config"]["branches"]) <= set(cfg["branches"]):      # a placebo-only run may get a cue later
        raise SystemExit("the new experiment must have all of the old one's branch names")
    fork = cfg["forks"][0]["name"]
    runs = {r["id"] for r in recs if r["type"] == "run" and (r.get("kind") == "root" or (
        r.get("kind") == "rollout" and r["branch"] == branch and str(r["fork"]).startswith(f"{fork}:")))}
    keep = [{**r, "branches": list(cfg["branches"])} if r["type"] == "fork" else r for r in recs if (r["type"] == "run" and r["id"] in runs)
            or (r["type"] in ("node", "label") and r["run"] in runs)
            or (r["type"] == "fork" and r["name"] == fork)]
    blobs = {r["workspace"] for r in keep if r.get("workspace")}
    blobs |= {h for m in list(blobs) for h in json.loads((old / "blobs" / m).read_text(encoding="utf-8")).values()}
    (new / "blobs").mkdir(parents=True, exist_ok=True)
    for h in sorted(blobs):
        if not (new / "blobs" / h).exists():
            shutil.copyfile(old / "blobs" / h, new / "blobs" / h)
    n = sum(r["type"] == "run" and r.get("kind") == "rollout" for r in keep)
    header = {**header, "experiment": cfg["experiment"]["name"], "config": cfg, "config_sha256": config_hash(cfg),
              "insert_tokens": {branch: (header.get("insert_tokens") or {}).get(branch)},
              "reused": {"from": header["experiment"], "branch": branch, "runs": n, "config_sha256": header["config_sha256"]}}
    tmp = new / "trace.jsonl.part"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [header, *keep]), encoding="utf-8")
    tmp.replace(new / "trace.jsonl")
    return n
