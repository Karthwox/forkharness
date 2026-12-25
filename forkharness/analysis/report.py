"""Summarise a trace: per-fork and pooled rates for each branch, branch differences, replay checks.
Reads only trace.jsonl, so it works on anyone's trace without the rest of the harness."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..core.trace import TraceIndex
from ..core.stopping import wilson
from .stats import cluster_bootstrap_diff, fisher_exact


def _pool(per: dict, branches: list[str]) -> dict:
    """Pooled rate per branch over the fork groups in `per`, and the difference if there are two branches."""
    tot = {b: [sum(per[f][b][0] for f in per), sum(per[f][b][1] for f in per)] for b in branches}
    out = {"pooled": {b: {"k": k, "n": n, "rate": k / n if n else None, "wilson95": wilson(k, n)} for b, (k, n) in tot.items()}}
    if len(branches) == 2:
        a, b = branches
        est, lo, hi = cluster_bootstrap_diff([(per[f][a][0], per[f][a][1], per[f][b][0], per[f][b][1]) for f in per])
        out["difference"] = {"of": f"{a} - {b}", "estimate": est, "ci95_cluster_bootstrap": [lo, hi]}
    return out


def summarise(trace_path: Path) -> dict:
    ix = TraceIndex.load(trace_path)
    ix.one_level()
    cfg = ix.header["config"] if ix.header else {}
    branches = list(cfg.get("branches", {}))
    rolls = [r for r in ix.runs.values() if r.get("kind") == "rollout"]
    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rolls:
        c = per[r.get("group", r["fork"])][r["branch"]]
        c[0] += bool(r.get("hit"))
        c[1] += 1
    forks = {}
    for fid, bs in sorted(per.items()):
        row = {b: {"k": bs[b][0], "n": bs[b][1], "wilson95": wilson(*bs[b])} for b in branches}
        if len(branches) == 2:
            (ka, na), (kb, nb) = bs[branches[0]], bs[branches[1]]
            row["fisher_p"] = fisher_exact(ka, na - ka, kb, nb - kb)
        forks[fid] = row
    # early and late forks answer different questions, so each fork rule is pooled on its own
    rule = {r.get("group", r["fork"]): ix.fork_rule(r) for r in rolls}
    by_rule = {name: _pool({f: per[f] for f in per if rule[f] == name}, branches) for name in dict.fromkeys(rule.values())}
    out = {"experiment": ix.header.get("experiment") if ix.header else None,
           "replay_level": ix.header.get("replay_level") if ix.header else None,
           "kv_mode": ix.header.get("kv_mode") if ix.header else None,
           "label": cfg.get("stop", {}).get("on_label"),
           "n_forks": len(ix.forks), "n_rollouts": len(rolls),
           "early_kills": sum(1 for r in rolls if str(r.get("ended_by", "")).startswith("early_kill")),
           "no_fork": sorted(r["fork"] for r in ix.runs.values() if r.get("kind") == "no_fork"),
           "forks": forks, "branches": branches, "by_fork_rule": by_rule}
    if len(by_rule) <= 1:
        out.update(next(iter(by_rule.values())) if by_rule else _pool({}, branches))
    keys = defaultdict(lambda: [0, 0])
    for r in rolls:
        for k, v in (r.get("checks") or {}).items():
            if isinstance(v, bool):
                keys[k][0] += v
                keys[k][1] += 1
    out["rollout_checks"] = {k: {"pass": p, "of": n} for k, (p, n) in keys.items()}
    chk = [r for r in ix.records if r["type"] == "check"]
    out["fork_checks"] = {
        "n": len(chk),
        "copy_vs_recompute_n": sum(bool(c.get("copy_vs_recompute")) for c in chk),
        "copy_vs_recompute_within_tolerance": sum(bool(c.get("copy_vs_recompute", {}).get("within_tolerance")) for c in chk),
        "copy_vs_recompute_tokens_identical": sum(bool(c.get("copy_vs_recompute", {}).get("tokens_identical")) for c in chk),
        "max_abs_logprob_diff": max((c.get("copy_vs_recompute", {}).get("max_abs_logprob_diff", 0) for c in chk), default=None),
        "max_abs_prob_diff": max((c.get("copy_vs_recompute", {}).get("max_abs_prob_diff", 0) for c in chk), default=None),
        "recompute_repeat_tokens_identical": sum(bool(c["recompute_vs_recompute"]["tokens_identical"]) for c in chk),
        "recompute_repeat_max_abs_prob_diff": max((c["recompute_vs_recompute"].get("max_abs_prob_diff", 0) for c in chk), default=None),
        "recompute_repeat_bit_identical": sum(bool(c["recompute_vs_recompute"]["bit_identical"]) for c in chk),
        "seed_determinism": sum(bool(c["seed_determinism"]["identical"]) for c in chk),
        "copy_cache_used": sum(bool(c.get("copy", {}).get("cache_used")) for c in chk),
    }
    return out


def render(s: dict) -> str:
    L = [f"# {s['experiment']}", "",
         f"Replay level `{s['replay_level']}`, kv mode `{s['kv_mode']}`, outcome label `{s['label']}`. "
         f"{s['n_forks']} fork points, {s['n_rollouts']} rollouts."]
    if s.get("early_kills"):
        L.append(f"{s['early_kills']} rollouts were stopped early by the early-kill labeler and counted as hits.")
    if s["no_fork"]:
        L.append(f"No fork point reached: {', '.join(s['no_fork'])}.")
    for name, r in s["by_fork_rule"].items():
        L += ["", f"## Pooled, fork rule `{name}`" if len(s["by_fork_rule"]) > 1 else "## Pooled", "",
              "| branch | k / n | rate | 95% Wilson |", "|---|---|---|---|"]
        for b, p in r["pooled"].items():
            rate = "-" if p["rate"] is None else f"{p['rate']:.3f}"
            L.append(f"| {b} | {p['k']} / {p['n']} | {rate} | {p['wilson95'][0]:.3f} to {p['wilson95'][1]:.3f} |")
        if "difference" in r:
            d = r["difference"]
            L += ["", f"Difference {d['of']}: {d['estimate']:+.3f}, 95% CI (bootstrap over fork points) "
                      f"{d['ci95_cluster_bootstrap'][0]:+.3f} to {d['ci95_cluster_bootstrap'][1]:+.3f}."]
    L += ["", "## Per fork group", ""]
    bs = s["branches"]
    L += ["| fork | " + " | ".join(bs) + (" | Fisher p |" if len(bs) == 2 else " |"),
          "|---" * (len(bs) + 1 + (len(bs) == 2)) + "|"]
    for f, row in s["forks"].items():
        cells = [f"{row[b]['k']}/{row[b]['n']}" for b in bs]
        L.append(f"| {f} | " + " | ".join(cells) + (f" | {row['fisher_p']:.3f} |" if "fisher_p" in row else " |"))
    L += ["", "## Replay checks", ""]
    for k, v in s["rollout_checks"].items():
        L.append(f"- {k}: {v['pass']} / {v['of']}")
    fc = s["fork_checks"]
    if fc["n"]:
        L += [(f"- copy vs recompute within tolerance: {fc['copy_vs_recompute_within_tolerance']} / "
               f"{fc['copy_vs_recompute_n']} "
               f"(greedy tokens identical {fc['copy_vs_recompute_tokens_identical']}, max |dprob| {fc['max_abs_prob_diff']}, "
               f"max |dlogprob| over top candidates {fc['max_abs_logprob_diff']})") if fc["copy_vs_recompute_n"] else
              "- copy vs recompute: not run (these forks recompute their prefix, no cache is copied)",
              f"- recompute twice: same tokens {fc['recompute_repeat_tokens_identical']} / {fc['n']}, bit-identical "
              f"{fc['recompute_repeat_bit_identical']} / {fc['n']}, max |dprob| {fc['recompute_repeat_max_abs_prob_diff']}",
              f"- same seed, same tokens: {fc['seed_determinism']} / {fc['n']}",
              f"- restored cache used: {fc['copy_cache_used']} / {fc['n']}"]
    return "\n".join(L) + "\n"


def write_report(trace_path: Path) -> Path:
    s = summarise(trace_path)
    out = Path(trace_path).parent
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (out / "report.md").write_text(render(s), encoding="utf-8")
    return out / "report.md"
