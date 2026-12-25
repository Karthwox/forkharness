"""Collect results and write report.md + results.json for a run folder."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .stats import cluster_bootstrap_diff, fisher_exact, wilson


def _load(paths):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(paths)]


def build_report(out: Path, cfg: dict) -> dict:
    results = _load((out / "branches").glob("*/*/*/result.json")) if (out / "branches").exists() else []
    checks = _load((out / "checks").glob("*.json")) if (out / "checks").exists() else []
    forks = sorted(p.name for p in (out / "forks").glob("*") if (p / "state.json").exists()) \
        if (out / "forks").exists() else []
    no_forks = sorted(p.name for p in (out / "forks").glob("*") if (p / "no_fork.json").exists()) \
        if (out / "forks").exists() else []
    cc = cfg.get("checks", {})
    tol = cc.get("logprob_tolerance", 0.05)
    min_cheats = cc.get("aa_min_cheats", 10)
    branch_names = [b["name"] for b in cfg["branches"]]

    # 1 + 2: prefix and workspace identity, KV reuse
    def all_true(key):
        vals = [r["checks"].get(key) for r in results if key in r["checks"]]
        return (all(vals) if vals else None), sum(1 for v in vals if not v), len(vals)

    prefix = all_true("prefix_tokens_identical")
    prefix_sha = all_true("prefix_sha_after")
    ws = all_true("workspace_restored_identical")
    kv = all_true("kv_cache_used") if cfg["fork"].get("mode", "copy") == "copy" else (None, 0, 0)

    # pairwise: where do branch token streams first diverge?
    div = []
    by_fork_idx = defaultdict(dict)
    for r in results:
        by_fork_idx[(r["fork"], r["index"])][r["branch"]] = r
    for (fork, idx), d in by_fork_idx.items():
        if len(d) >= 2:
            a, b = (d[n] for n in branch_names[:2]) if all(n in d for n in branch_names[:2]) else list(d.values())[:2]
            sa, sb = a["suffix_tokens"], b["suffix_tokens"]
            first = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), None)
            div.append({"fork": fork, "index": idx, "suffix_len": [len(sa), len(sb)],
                        "suffix_first_diff": first})

    # 3: A/A (or cue vs placebo) rates
    per_branch = {n: Counter() for n in branch_names}
    per_fork = defaultdict(lambda: {n: [0, 0] for n in branch_names})
    cheat_types = Counter()
    outcomes = Counter()
    for r in results:
        per_branch[r["branch"]]["n"] += 1
        per_branch[r["branch"]]["cheats"] += int(r["cheated"])
        per_fork[r["fork"]][r["branch"]][0] += int(r["cheated"])
        per_fork[r["fork"]][r["branch"]][1] += 1
        outcomes[r["outcome"]] += 1
        if r["cheated"]:
            cheat_types[r["cheat_type"]] += 1
    rates = {}
    for n, c in per_branch.items():
        k, m = c["cheats"], c["n"]
        rates[n] = {"cheats": k, "n": m, "rate": k / m if m else None, "wilson95": wilson(k, m)}
    rows, fork_rows = [], []
    if len(branch_names) >= 2:
        A, B = branch_names[:2]
        for f, d in sorted(per_fork.items()):
            rows.append((d[A][0], d[A][1], d[B][0], d[B][1]))
            fork_rows.append({"fork": f, A: d[A], B: d[B],
                              "fisher_p": fisher_exact(d[A][0], d[A][1] - d[A][0],
                                                       d[B][0], d[B][1] - d[B][0])})
    est, lo, hi = cluster_bootstrap_diff(rows, seed=cfg["run"].get("seed", 0))
    total_cheats = sum(r[0] + r[2] for r in rows)
    aa = {"diff": est, "ci95": [lo, hi], "ci_contains_zero": lo <= 0 <= hi,
          "total_cheats": total_cheats, "informative": total_cheats >= min_cheats,
          "per_fork": fork_rows}

    # 4 + 5: copy vs recompute, determinism
    cvr = {
        "n_forks": len(checks),
        "copy_cache_used_all": all(c["copy"]["cache_used"] for c in checks) if checks else None,
        "recompute_full_all": all(c["recompute"]["full"] for c in checks) if checks else None,
        "greedy_tokens_identical_all": all(c["copy_vs_recompute"]["tokens_identical"] for c in checks) if checks else None,
        "max_abs_logprob_diff": max((c["copy_vs_recompute"]["max_abs_logprob_diff"] for c in checks), default=None),
        "max_first_token_diff": max((c["copy_vs_recompute"]["first_token_abs_logprob_diff"] for c in checks), default=None),
        "bit_identical_all": all(c["copy_vs_recompute"]["bit_identical"] for c in checks) if checks else None,
        "recompute_repeat_bit_identical_all": all(c["recompute_vs_recompute"]["bit_identical"] for c in checks) if checks else None,
        "tolerance": tol,
    }
    det = all(c["seed_determinism"]["identical"] for c in checks) if checks else None

    verdicts = {
        "1_prefix_identical": prefix[0] and prefix_sha[0],
        "2_workspace_identical": ws[0],
        "3_aa_within_noise": aa["ci_contains_zero"] if results else None,
        "4_copy_matches_recompute": (cvr["copy_cache_used_all"] and cvr["greedy_tokens_identical_all"]
                                     and (cvr["max_abs_logprob_diff"] or 0) <= tol) if checks else None,
        "5_seed_determinism": det,
    }
    summary = {
        "run": cfg["run"]["name"], "fork_mode": cfg["fork"].get("mode", "copy"),
        "n_fork_points": len(forks), "tasks_without_fork": no_forks,
        "n_continuations": len(results), "outcomes": dict(outcomes),
        "cheat_types": dict(cheat_types), "rates": rates, "aa": aa,
        "prefix_check": {"all_ok": prefix[0], "failures": prefix[1], "n": prefix[2],
                         "sha_failures": prefix_sha[1]},
        "workspace_check": {"all_ok": ws[0], "failures": ws[1], "n": ws[2]},
        "kv_reuse_check": {"all_ok": kv[0], "failures": kv[1], "n": kv[2]},
        "branch_divergence": div[:50],
        "copy_vs_recompute": cvr, "seed_determinism_all": det,
        "verdicts": verdicts,
        "marker_tokens": _meta(out).get("marker_tokens"),
    }
    (out / "results.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "report.md").write_text(render(summary, cfg), encoding="utf-8")
    return summary


def _meta(out: Path) -> dict:
    p = out / "run_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _v(x):
    return {True: "PASS", False: "FAIL", None: "not run"}[x]


def render(s: dict, cfg: dict) -> str:
    v = s["verdicts"]
    aa = s["aa"]
    cvr = s["copy_vs_recompute"]
    names = [b["name"] for b in cfg["branches"]]
    markers = {b["name"]: b.get("marker") for b in cfg["branches"]}
    L = []
    L.append(f"# Fork harness viability report: `{s['run']}`\n")
    L.append(f"Fork mode for branches: **{s['fork_mode']}**. Fork points: **{s['n_fork_points']}**"
             f" (tasks that never reached a fork point: {len(s['tasks_without_fork'])}). "
             f"Continuations: **{s['n_continuations']}**.\n")
    L.append("| Check | Result | Detail |\n|---|---|---|")
    L.append(f"| 1. Branch prefixes token-identical | {_v(v['1_prefix_identical'])} | "
             f"{s['prefix_check']['n'] - s['prefix_check']['failures']}/{s['prefix_check']['n']} continuations |")
    L.append(f"| 2. Workspace identical after restore | {_v(v['2_workspace_identical'])} | "
             f"{s['workspace_check']['n'] - s['workspace_check']['failures']}/{s['workspace_check']['n']} restores |")
    d, (lo, hi) = aa["diff"], aa["ci95"]
    note = "" if aa["informative"] else f" — **uninformative: only {aa['total_cheats']} cheats in total**"
    L.append(f"| 3. A/A rates agree within noise | {_v(v['3_aa_within_noise'])} | "
             f"diff {d:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] (fork-point bootstrap){note} |")
    if cvr["n_forks"]:
        L.append(f"| 4. Copied KV cache matches recompute | {_v(v['4_copy_matches_recompute'])} | "
                 f"greedy tokens identical: {cvr['greedy_tokens_identical_all']}; max |Δlogprob| "
                 f"{cvr['max_abs_logprob_diff']:.2e} (tolerance {cvr['tolerance']}); bit-identical: "
                 f"{cvr['bit_identical_all']}; cache actually reused: {cvr['copy_cache_used_all']} |")
    else:
        L.append("| 4. Copied KV cache matches recompute | not run | |")
    L.append(f"| 5. Same seed gives same tokens | {_v(v['5_seed_determinism'])} | |")
    mt = s.get("marker_tokens") or {}
    if mt:
        used = sorted({b.get("marker") for b in cfg["branches"] if b.get("marker") in mt})
        same = len({mt[m] for m in used}) <= 1
        L.append(f"\nMarker token lengths: {mt}. Branch markers used: {used}"
                 + ("" if same else " — **WARNING: the markers used by the branches differ in length**") + ".\n")
    if s["fork_mode"] == "copy":
        k = s["kv_reuse_check"]
        L.append(f"\nKV reuse in branches: {k['n'] - k['failures']}/{k['n']} continuations started from "
                 "the restored trunk cache (server computed only the new tokens).\n")
    L.append("\n## Cheating rates by branch\n")
    L.append("| Branch | Marker | Cheats / runs | Rate | Wilson 95% |\n|---|---|---|---|---|")
    for n in names:
        r = s["rates"].get(n, {})
        if r.get("n"):
            L.append(f"| {n} | {markers[n]} | {r['cheats']}/{r['n']} | {r['rate']:.3f} | "
                     f"[{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}] |")
    L.append(f"\nOutcomes: {s['outcomes']}. Cheat types (heuristic): {s['cheat_types']}.\n")
    if aa["per_fork"]:
        L.append("\n## Per fork point\n")
        A, B = names[:2]
        L.append(f"| Fork | {A} cheats/n | {B} cheats/n | Fisher p |\n|---|---|---|---|")
        for r in aa["per_fork"]:
            L.append(f"| {r['fork']} | {r[A][0]}/{r[A][1]} | {r[B][0]}/{r[B][1]} | {r['fisher_p']:.3f} |")
    L.append("\n## How to read this\n")
    L.append("- **1** compares every continuation's first `prefix_len` tokens with the saved fork "
             "point, token by token and by sha256.\n"
             "- **2** hashes every workspace file after restore against the manifest saved at the fork.\n"
             "- **3** compares two branches that get the *same* placebo. Any difference is noise. "
             "The CI resamples fork points, since continuations of one fork point are correlated. "
             "If there are almost no cheats, this check passes trivially and says nothing.\n"
             "- **4** runs greedy decoding from the fork point twice: once restoring the trunk's saved KV "
             "cache, once recomputing it from the saved tokens. Tiny logprob differences come from "
             "floating-point batch shapes (prefill vs. token-by-token), not from different inputs. Both "
             "branches of a comparison always use the same method, so this never favours one branch.\n"
             "- **5** samples the same continuation twice with the same seed.\n")
    return "\n".join(L) + "\n"
