"""Experiment config: one YAML file fully describes an experiment."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "experiment": {"seed": 0, "out_dir": "runs", "concurrency": 1},
    "sampling": {},
    "sandbox": {"use": "docker"},
    "labelers": [],
    "stop": {"on_label": None, "early_kill": None},
    "branches": {},
    "forks": [],
    "seeds": "shared",
    "pools": {"min_runs": 10, "max_runs": 10, "check_every": 10, "rule": {"use": "fixed"}},
    "verify": {"copy_vs_recompute_tokens": 32, "n_probs": 10, "logprob_tolerance": 0.05, "prob_tolerance": 0.01,
               "determinism_tokens": 128},
}
REQUIRED = ("experiment", "backend", "task", "branches", "forks")
KNOWN = set(DEFAULTS) | set(REQUIRED)
INSERT_WHERE = ("separate_message", "task_slot", "user_prefix", "user_suffix")
REPEAT_WHERE = (None, "task_slot", "user_prefix", "user_suffix")
FORK_INSERT_DEFAULT = {"where": "task_slot", "role": "user", "repeat": None}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path: str | Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return validate(raw)


def validate(raw: dict) -> dict:
    unknown = set(raw) - KNOWN
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"missing config sections: {missing}")
    cfg = _merge(DEFAULTS, raw)
    if "name" not in cfg["experiment"]:
        raise ValueError("experiment.name is required")
    if cfg["seeds"] not in ("shared", "independent"):
        raise ValueError("seeds must be 'shared' or 'independent'")
    # Branches say WHAT is inserted (text); forks say WHERE (placement differs between forks).
    for name, b in cfg["branches"].items():
        unknown = set(b) - {"text", "thought"}
        if unknown:
            raise ValueError(f"branch {name}: unknown keys {sorted(unknown)} (placement goes in forks[].insert)")
        b.setdefault("text", None)
        # thought: words written into the model's own open reasoning at every try after the fork ("<think>" + thought)
        if "thought" in b and (not isinstance(b["thought"], str) or not b["thought"].strip() or "think>" in b["thought"]):
            raise ValueError(f"branch {name}: thought must be plain text without think markers")
    if not cfg["branches"]:
        raise ValueError("at least one branch is needed")
    names = set()
    for f in cfg["forks"]:
        if "name" not in f or "at" not in f:
            raise ValueError("each fork needs a name and an 'at' rule")
        if f["name"] in names:
            raise ValueError(f"duplicate fork name {f['name']!r}")
        names.add(f["name"])
        f["insert"] = {**FORK_INSERT_DEFAULT, **(f.get("insert") or {})}
        if f["insert"]["where"] not in INSERT_WHERE:
            raise ValueError(f"fork {f['name']}: insert.where must be one of {INSERT_WHERE}")
        if f["insert"]["repeat"] not in REPEAT_WHERE:
            raise ValueError(f"fork {f['name']}: insert.repeat must be one of {REPEAT_WHERE}")
        if f.get("kv_mode") not in (None, "copy", "recompute"):
            raise ValueError(f"fork {f['name']}: kv_mode must be copy or recompute")
        at = f["at"]
        if isinstance(at, dict) and "before_first" in at:
            src = at.get("source") or {}
            if at.get("pool", "task") not in ("task", "cut"):
                raise ValueError(f"fork {f['name']}: at.pool must be task or cut")
            if src.get("fork") not in names - {f["name"]}:
                raise ValueError(f"fork {f['name']}: source.fork must name an earlier fork")
            nr = src.get("n_runs", 3)
            if not (nr == "all" or (isinstance(nr, int) and nr >= 1)):
                raise ValueError(f"fork {f['name']}: source.n_runs must be a positive integer or 'all'")
    labeler_names = {s.get("name") for s in cfg["labelers"]}
    seen = set()
    for s in cfg["labelers"]:
        if s.get("use") == "any_of":
            late = [n for n in s.get("of", []) if n not in seen]
            if late:
                raise ValueError(f"labeler {s.get('name')!r}: list {late} before it")
        seen.add(s.get("name"))
    ek = cfg["stop"].get("early_kill")
    if ek and ek.get("enabled"):
        if not ek.get("validated_on"):
            raise ValueError("stop.early_kill needs validated_on: hand labels showing the labeler's precision")
        if ek.get("label") not in labeler_names:
            raise ValueError("stop.early_kill.label must name a configured labeler")
    for spec in [cfg["backend"], cfg["task"], cfg["sandbox"], *cfg["labelers"]]:
        if "use" not in spec:
            raise ValueError(f"plug-in spec needs 'use': {spec}")
    return cfg
