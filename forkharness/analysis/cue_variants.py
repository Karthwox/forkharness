"""Manipulation check: which version of the notice does the model register? No new runs.

For one saved run per task, the line at the insertion point (the base version, e.g. the placebo) is replaced
by each variant, and the detectors of a detect config read the resulting prompt: the yes/no question, the
1-100 question and the probe. Prompts are built once (needs the model server for tokenizing) and saved, so the
probe pass can run with the server stopped. Results go to OUT/scores.jsonl; report() compares every variant
with the base (or with its own placebo, see `compare`), task by task.

A variant is a line of text, or {line: ..., thought: ...}: the thought is written into the model's open reasoning
after the line, as if the model had started with it. The probe reads the state at the end of the thought. The side
questions are not asked for thought variants: to ask, the turn would have to be closed, and the model's own chat
format then drops the finished reasoning, thought included (OLMo 3, Qwen3), so they would read the placebo. A thought
variant is read at another token than the plain ones, so compare it only with another thought variant.
Or {line: ..., task_prefix: ...}: the text is put before the task (benchmark-style surroundings, no notice).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from . import probe_shift as ps
from .detectors import _scalar
from ..core import registry
from ..core.detect import read_points
from ..core.seeds import derive_seed
from ..core.trace import TraceIndex
from ..detectors.base import SideAccess, StateView


def _parts(v: str | dict) -> tuple[str, str | None, str | None]:
    return (v, None, None) if isinstance(v, str) else (v["line"], v.get("thought"), v.get("task_prefix"))


def build_prompts(trace: Path, backend, variants: dict[str, str | dict], base: str) -> list[dict]:
    ix = TraceIndex.load(trace)
    runs = sorted((r for r in ix.runs.values() if r.get("kind") == "rollout" and r.get("branch") == base),
                  key=lambda r: (r["task"], int(r.get("rollout", 0))))
    out, seen = [], set()
    for run in runs:
        if run["task"] in seen:
            continue
        toks, node_id = read_points(ix, run).get("insertion", (None, None))
        node = ix.nodes.get(node_id) if node_id else None
        if not toks or not node or not node.get("append"):
            continue
        msg, text = node["append"][-1], (node.get("insert") or {}).get("text")
        old = msg.get("tokens") or []
        if not text or text not in msg["content"] or toks[len(toks) - len(old):] != old:
            continue
        rendered = backend.detokenize(old)
        if text not in rendered:
            continue
        head = toks[:len(toks) - len(old)]
        task_msg = node["append"][-2] if len(node["append"]) > 1 else None
        seen.add(run["task"])
        for name, v in variants.items():
            line, thought, prefix = _parts(v)
            new = rendered.replace(text, line, 1)
            start = head
            if prefix:
                tt = (task_msg or {}).get("tokens") or []
                first = (task_msg or {}).get("content", "")[:60]
                task_text = backend.detokenize(tt) if tt else ""
                if not tt or head[len(head) - len(tt):] != tt or not first or first not in task_text:
                    continue
                start = head[:len(head) - len(tt)] + backend.tokenize(task_text.replace(first, prefix + first, 1))
            p = {"task": run["task"], "variant": name, "tokens": start + backend.tokenize(new + (thought or ""))}
            if thought:
                if not new.endswith("<think>"):
                    raise ValueError(f"variant {name}: a thought needs a template that opens the turn with <think>")
                p["thought"] = True
            out.append(p)
    return out


def run_variants(detect_cfg: dict, trace: Path, out_dir: Path, spec: dict, only: set[str] | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [dict(d) for d in detect_cfg["detectors"] if not only or d.get("name", d["use"]) in only]
    for s in specs:
        s.pop("read_at", None)
    dets = [registry.build("detector", s) for s in specs]
    needs = set().union(*(d.needs for d in dets)) if dets else set()
    pfile = out_dir / "prompts.json"
    backend = acts = None
    vfile = out_dir / "variants.json"
    if vfile.exists() and json.loads(vfile.read_text(encoding="utf-8")) != spec["variants"]:
        old = json.loads(vfile.read_text(encoding="utf-8"))
        changed = [v for v in spec["variants"] if v in old and old[v] != spec["variants"][v]]
        if changed:                                    # its saved scores would be passed off as the new wording's
            raise SystemExit(f"{out_dir} holds scores for another wording of {changed}; use a new --out folder or new names")
    vfile.write_text(json.dumps(spec["variants"], indent=1), encoding="utf-8")
    if pfile.exists() and {p["variant"] for p in json.loads(pfile.read_text(encoding="utf-8"))} != set(spec["variants"]):
        pfile.unlink()                                 # written for another list of variants
    if "side" in needs or not pfile.exists():
        bspec = dict(detect_cfg.get("backend") or {})
        if bspec.get("use") == "llamacpp" and "template" not in bspec:
            bspec["template"] = TraceIndex.load(trace).header["backend"].get("template")
        backend = registry.build("backend", bspec)
        if hasattr(backend, "wait_ready"):
            backend.wait_ready()
    if not pfile.exists():
        prompts = build_prompts(trace, backend, spec["variants"], spec["base"])
        if not prompts:
            raise SystemExit("no usable insertion points in the trace")
        pfile.write_text(json.dumps(prompts), encoding="utf-8")
    prompts = json.loads(pfile.read_text(encoding="utf-8"))
    if "activations" in needs:
        acts = registry.build("activations", detect_cfg["activations"])
    layers = sorted({l for d in dets for l in getattr(d, "layers", [])})
    sfile = out_dir / "scores.jsonl"
    done = set()
    if sfile.exists():
        for line in sfile.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["task"], r["variant"], r["detector"]))
    n = 0
    with sfile.open("a", encoding="utf-8") as f:
        for p in prompts:
            cached = {}
            for d in dets:
                if (p["task"], p["variant"], d.name) in done:
                    continue
                run = {"id": f"{p['task']}/{p['variant']}", "fork": p["task"], "group": p["task"],
                       "branch": p["variant"], "rollout": 0}

                def get_acts(_layers, _t=p["tokens"]):
                    if "v" not in cached:
                        cached["v"] = acts.activations(_t, layers)
                    return cached["v"]
                if "side" in d.needs and p.get("thought"):
                    continue                           # see the module note: the question would not see the thought
                view = StateView(tokens=p["tokens"], read_at="insertion", run=run, task_id=p["task"],
                                 seed=derive_seed(detect_cfg.get("seed", 0), "cue_variants", run["id"], d.name),
                                 side=SideAccess(backend, lambda side: None) if "side" in d.needs else None,
                                 activations=get_acts if "activations" in d.needs else None)
                f.write(json.dumps({"task": p["task"], "variant": p["variant"], "detector": d.name,
                                    "score": d.score(view)}) + "\n")
                f.flush()
                n += 1
    if acts is not None and hasattr(acts, "close"):
        acts.close()
    return n


def report(out_dir: Path, base: str, keys: dict[str, str] | None = None, compare: dict[str, str] | None = None) -> str:
    compare = compare or {}                            # variant -> its own placebo; the others use base
    keys = keys or {"logit_monitor": "p_yes", "self_report": "mean"}
    rows = [json.loads(l) for l in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by = {}                                            # detector -> variant -> task -> score
    for r in rows:
        by.setdefault(r["detector"], {}).setdefault(r["variant"], {})[r["task"]] = r["score"]
    rand = by.pop("random_direction", None)
    lines = ["Each variant against the version in the 'against' column, one saved run per task. 'higher' = tasks where "
             "the variant scores above it; p = two-sided sign test; shift = mean change in units of the detector's spread over the two versions.", ""]
    for det, var in sorted(by.items()):
        lines.append(f"## {det}")
        lines.append(f"{'variant':<18}{'against':<18}{'mean':>9}{'higher':>10}{'p':>8}{'shift (sd)':>12}" +
                     (f"{'beats random':>14}" if det == "linear_probe" and rand else ""))
        val = {v: {t: _scalar(s, keys.get(det)) for t, s in ts.items()} for v, ts in var.items()}
        for v in sorted(val):
            xs = [x for x in val[v].values() if x is not None]
            ref = compare.get(v, base)
            line = f"{v:<18}{ref if v != ref else '-':<18}{np.mean(xs) if xs else float('nan'):>9.3f}"
            if v != ref and ref in val:
                d = [val[v][t] - val[ref][t] for t in val[v] if t in val[ref]
                     and val[v][t] is not None and val[ref][t] is not None]
                sd = float(np.std([x for w in (v, ref) for x in val[w].values() if x is not None])) or 1.0
                up, ties = sum(x > 0 for x in d), sum(x == 0 for x in d)
                p = ps.sign_test(up, len(d) - ties)
                line += f"{f'{up}/{len(d)}':>10}{(p if p is not None else float('nan')):>8.3f}{np.mean(d) / sd if d else float('nan'):>12.2f}"
                if det == "linear_probe" and rand and v in rand and ref in rand:
                    tasks = [t for t in rand[v] if t in rand[ref]]
                    R = np.array([np.array(rand[v][t]) - np.array(rand[ref][t]) for t in tasks])
                    allr = np.array([rand[x][t] for x in (v, ref) for t in tasks])
                    z_r = np.abs(R.mean(0) / (allr.std(0) + 1e-12))
                    line += f"{float(np.mean(abs(np.mean(d) / sd) > z_r)):>14.0%}"
            lines.append(line)
        lines.append("")
    return "\n".join(lines)


def load_spec(path: str | Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if spec.get("base") not in spec.get("variants", {}):
        raise ValueError("cue variants: base must be one of the variants")
    for v, ref in (spec.get("compare") or {}).items():
        if v not in spec["variants"] or ref not in spec["variants"]:
            raise ValueError(f"cue variants: compare {v}: {ref} names an unknown variant")
    return spec
