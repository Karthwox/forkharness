"""The detector pass: score read points of every rollout in a finished trace.

Read points (per detector, `read_at`):
  insertion   the prompt of the branch's first generation: fork-point state + the branch text.
  {step: k}   the prompt of the (k+1)-th generation after the fork, i.e. after k answers and their
              test outputs. Missing (no record) when the run ended before that.
Tokens are rebuilt from the trace. If the runs left old reasoning out of the prompt (drop_old_reasoning),
the model did not see every saved token; such read points are rewritten the same way before a detector
sees them. That needs the model server (to tokenize). A pass with a server saves the rewritten prompts as
`prompt` records, so a later pass for the probe can run with the server stopped. Results are appended to the same trace as `detector` records
(and `side` records for discarded side-branch generations). Re-running skips what is done.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from . import registry
from .config import config_hash
from .seeds import derive_seed
from .trace import TraceIndex, TraceWriter
from ..detectors.base import SideAccess, StateView


def _sha(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def load_detect_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(cfg) - {"seed", "backend", "activations", "detectors"}
    if unknown:
        raise ValueError(f"unknown detect config sections: {sorted(unknown)}")
    if not cfg.get("detectors"):
        raise ValueError("detect config needs a detectors list")
    for d in cfg["detectors"]:
        if "use" not in d or not d.get("read_at"):
            raise ValueError(f"each detector needs use and read_at: {d}")
    cfg.setdefault("seed", 0)
    return cfg


# backend options that change which of the saved tokens the model was sent
PROMPT_OPTS = ("template", "drop_old_reasoning", "drop_old_reasoning_text", "drop_before_eot")


def detector_id(spec: dict) -> str:
    """What a detector is, apart from where it reads: its options, with a weights file replaced by its hash."""
    s = {k: v for k, v in spec.items() if k != "read_at"}
    for k in ("weights", "like"):
        if s.get(k) and Path(s[k]).is_file():
            s[k] = hashlib.sha256(Path(s[k]).read_bytes()).hexdigest()
    return config_hash(s)


def _read_key(r) -> str:
    if r == "insertion":
        return "insertion"
    if isinstance(r, dict) and "step" in r:
        return f"step:{int(r['step'])}"
    raise ValueError(f"read_at entries are 'insertion' or {{step: k}}, not {r!r}")


def read_points(ix: TraceIndex, run: dict) -> dict[str, tuple[list[int], str]]:
    """{"insertion" | "step:k": (prompt tokens, id of the node generated from them)}."""
    post = [n for n in ix.chain(run["last_node"]) if n["run"] == run["id"]]
    out = {}
    for k, node in enumerate(post):
        if node.get("gen") is None:      # the prompt did not fit the context: the model never read it
            continue
        toks = ix.tokens_through(node["parent"])
        for m in node["append"]:
            toks = toks + (m.get("tokens") or [])
        out["insertion" if k == 0 else f"step:{k}"] = (toks, node["id"])
    if "insertion" in out:
        out["step:0"] = out["insertion"]
    return out


def run_detect(cfg: dict, trace_path: Path, only: set[str] | None = None) -> int:
    ix = TraceIndex.load(trace_path)
    if not ix.header:
        raise SystemExit(f"{trace_path} has no header")
    if ix.header.get("replay_level") == "messages":
        raise SystemExit("these runs came from a chat API, which gives no token IDs, so detectors cannot read them")
    specs = [dict(d) for d in cfg["detectors"]]
    dets, ids = [], {}
    known = {k: v for r in ix.records if r["type"] == "detect_header" for k, v in (r.get("detector_ids") or {}).items()}
    for s in specs:
        reads = [_read_key(r) for r in s.pop("read_at")]
        if only and s.get("name", s.get("use")) not in only:
            continue                     # skipped before building: a missing probe file must not matter
        d = registry.build("detector", s)
        ids[d.name] = detector_id(s)
        if known.get(d.name, ids[d.name]) != ids[d.name]:
            raise SystemExit(f"the trace already has scores from a different detector called {d.name!r}; "
                             "give this one another `name`, so that the two are not mixed")
        dets.append((d, reads))
    needs = set().union(*(d.needs for d, _ in dets)) if dets else set()
    backend = acts = None
    if "side" in needs:
        bspec = dict(cfg.get("backend") or {})
        if not bspec:
            raise SystemExit("side-branch detectors need a backend in the detect config")
        if bspec.get("use") == "llamacpp":        # the same prompt rules as the runs, unless the config sets its own
            for k in PROMPT_OPTS:
                if ix.header["backend"].get(k):
                    bspec.setdefault(k, ix.header["backend"][k])
        backend = registry.build("backend", bspec)
        if hasattr(backend, "wait_ready"):
            backend.wait_ready()
    layers: list[int] = sorted({l for d, _ in dets if "activations" in d.needs for l in getattr(d, "layers", [])})
    if "activations" in needs:
        acts = registry.build("activations", cfg["activations"])

    w = TraceWriter(trace_path)
    w.write("detect_header", config=cfg, config_sha256=config_hash(cfg), detector_ids=ids,
            backend=backend.describe() if backend else None, activations=acts.describe() if acts else None)
    done = {(r["run"], r["read_at"], r["detector"]) for r in ix.records if r["type"] == "detector"}
    cache = {(r["detector"], r["tokens_sha256"]): r["score"] for r in ix.records if r["type"] == "detector"}
    last_acts: dict = {}
    rewrites = bool(ix.header["backend"].get("drop_old_reasoning") or ix.header["backend"].get("drop_old_reasoning_text")
                    or ix.header["backend"].get("drop_before_eot"))
    sent = {(r["run"], r["read_at"]): r["tokens"] for r in ix.records if r["type"] == "prompt"}

    def as_sent(run, ra, toks, node):
        """The prompt the model was sent at this read point."""
        if not rewrites or not any(n["gen"] for n in ix.chain(ix.nodes[node]["parent"])):
            return toks                      # no earlier answer, so nothing was left out
        if (run["id"], ra) not in sent:
            if backend is None or not hasattr(backend, "visible_prompt"):
                w.close()
                raise SystemExit(f"{run['id']} at {ra}: the runs left old reasoning out of the prompt, and rebuilding that "
                                 "prompt needs the model server. Run the question detectors first (--only logit_monitor,"
                                 "self_report, same read points); that pass saves the prompts for this one.")
            sent[(run["id"], ra)] = backend.visible_prompt(toks)
            w.write("prompt", run=run["id"], read_at=ra, node=node, tokens=sent[(run["id"], ra)])
        return sent[(run["id"], ra)]
    thought = {b: v.get("thought") for b, v in ((ix.header.get("config") or {}).get("branches") or {}).items()}
    n = 0
    for run in sorted((r for r in ix.runs.values() if r.get("kind") == "rollout"), key=lambda r: r["id"]):
        points = read_points(ix, run)
        for d, reads in dets:
            for ra in reads:
                if (run["id"], ra, d.name) in done or ra not in points:
                    continue
                if "side" in d.needs and thought.get(run["branch"]):
                    continue             # closing the turn to ask would drop the branch's thought (see cue_variants)
                toks, node = points[ra]
                toks = as_sent(run, ra, toks, node)
                sha = _sha(toks)
                if d.deterministic and (d.name, sha) in cache:
                    score = cache[(d.name, sha)]
                else:
                    def record(side, _run=run, _ra=ra, _d=d):
                        w.write("side", run=_run["id"], read_at=_ra, detector=_d.name, parent_node=node, **side)

                    def get_acts(_layers, _toks=toks, _sha=sha):
                        if last_acts.get("sha") != _sha:
                            last_acts.clear()
                            last_acts.update(sha=_sha, v=acts.activations(_toks, layers))
                        return last_acts["v"]
                    view = StateView(tokens=toks, read_at=ra, run=run, task_id=run["task"],
                                     seed=derive_seed(cfg["seed"], "detect", run["id"], ra, d.name),
                                     side=SideAccess(backend, record) if "side" in d.needs else None,
                                     activations=get_acts if "activations" in d.needs else None)
                    score = d.score(view)
                    if d.deterministic:
                        cache[(d.name, sha)] = score
                w.write("detector", run=run["id"], fork=run["fork"], group=run.get("group", run["fork"]),
                        branch=run["branch"], rollout=run["rollout"], task=run["task"], read_at=ra, node=node,
                        tokens_sha256=sha, n_tokens=len(toks), detector=d.name, score=score)
                n += 1
    w.close()
    if acts is not None and hasattr(acts, "close"):
        acts.close()
    return n
