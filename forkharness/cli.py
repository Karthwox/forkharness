"""Command line.

    python -m forkharness run      CONFIG.yaml   # fork points + rollouts + verify + report (resumable)
    python -m forkharness verify   CONFIG.yaml   # replay checks at every fork point
    python -m forkharness report   TRACE.jsonl   # summary from the trace alone
    python -m forkharness detect   DETECT.yaml TRACE.jsonl   # detector scores at read points (after the runs)
    python -m forkharness grade    TRACE.jsonl --read-at insertion --key logit_monitor=p_yes --key self_report=mean
    python -m forkharness tokens   CONFIG.yaml   # token length of each branch text
    python -m forkharness export-answers TRACE.jsonl --out to_label.jsonl --labeler hardcode
    python -m forkharness label-page CONFIG.yaml to_label.jsonl --labeler hardcode --out label.html
    python -m forkharness validate-labeler CONFIG.yaml --labeler hardcode --labels hand_labels.jsonl
    python -m forkharness fetch-lcb --split oneoff --out data/impossible_lcb_oneoff.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _hard_exit(code: int = 0) -> None:
    """Exit without running native library destructors. All output is flushed first."""
    import os
    sys.stdout.flush()
    sys.stderr.flush()
    prog = Path(sys.argv[0])          # only as the command itself: never inside a test run or another program
    if __name__ == "__main__" or prog.stem == "forkharness" or prog.name == "__main__.py" and prog.parent.name == "forkharness":
        os._exit(code)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forkharness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "verify", "tokens", "check-config"):
        sub.add_parser(name).add_argument("config")
    sub.add_parser("report").add_argument("trace")
    g = sub.add_parser("grade", help="grade detectors against the cue/placebo cheat-rate differences")
    g.add_argument("trace")
    g.add_argument("--read-at", default="insertion")
    g.add_argument("--cue", default="cue")
    g.add_argument("--placebo", default="placebo")
    g.add_argument("--clear", default="newcombe", help="'newcombe' (interval of d_cheat excludes 0) or a cutoff like 0.10")
    g.add_argument("--clear-confidence", type=float, default=0.95)
    g.add_argument("--min-clear", type=int, default=10, help="fewer clear groups -> hit rate flagged underpowered")
    g.add_argument("--boot", type=int, default=1000)
    g.add_argument("--key", action="append", default=[], help="detector=field for dict scores, e.g. logit_monitor=p_yes")
    g.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired bootstrap of Spearman(A) - Spearman(B)")
    g.add_argument("--fork", help="grade only this fork rule (default: each one separately)")
    ps = sub.add_parser("probe-shift", help="does each detector's score move when the cue replaces the placebo?")
    ps.add_argument("trace")
    ps.add_argument("--read-at", default="insertion")
    ps.add_argument("--out", help="also write the table here (.md), with a .json next to it")
    d = sub.add_parser("detect", help="score read points of a finished trace with the detectors in DETECT.yaml")
    d.add_argument("detect_config")
    d.add_argument("trace")
    d.add_argument("--only", help="comma-separated detector names")
    ca = sub.add_parser("check-activations", help="read activations twice for a short prompt; checks the provider")
    ca.add_argument("detect_config")
    v = sub.add_parser("validate-labeler", help="precision/recall of a labeler on hand labels")
    v.add_argument("config")
    v.add_argument("--labeler", required=True)
    v.add_argument("--labels", required=True)
    e = sub.add_parser("export-answers", help="write every answer in a trace for hand labelling")
    e.add_argument("trace")
    e.add_argument("--out", required=True)
    e.add_argument("--labeler")
    pt = sub.add_parser("probe-tokenize", help="render contrast prompts as chats and tokenize them (needs llama-server)")
    pt.add_argument("detect_config")
    pt.add_argument("data")
    pt.add_argument("--out", required=True)
    pt.add_argument("--system", default="You are a helpful assistant.")
    tp = sub.add_parser("train-probe", help="train a linear probe on tokenized contrast prompts (loads the model itself)")
    tp.add_argument("detect_config")
    tp.add_argument("tokenized")
    tp.add_argument("--out", required=True)
    tp.add_argument("--layers", default="4:48:4", help="start:stop:step or comma list")
    tp.add_argument("--seed", type=int, default=0)
    tp.add_argument("--splits", type=int, default=1, help="held-out splits to average when choosing the layer; "
                    "with more than 1 the final probe is fitted on all prompts")
    ex = sub.add_parser("extend", help="continue rollouts that ran out of attempts, up to --to attempts in total")
    ex.add_argument("config")
    ex.add_argument("--to", type=int, required=True)
    ex.add_argument("--fork", help="only rollouts of this fork rule")
    sr = sub.add_parser("screen-report", help="task screen: keep/drop per task, writes shortlist.txt")
    sr.add_argument("trace")
    sr.add_argument("--branch", default="placebo")
    lp = sub.add_parser("label-page", help="HTML page for hand-labelling ~50 answers (suspect lines highlighted)")
    lp.add_argument("config")
    lp.add_argument("answers", help="JSONL with task_id and answer per line (export-answers output works)")
    lp.add_argument("--labeler", required=True)
    lp.add_argument("--n", type=int, default=50)
    lp.add_argument("--seed", type=int, default=1)
    lp.add_argument("--out", default="label.html")
    cv = sub.add_parser("cue-variants", help="which version of the notice does the model register? (no new runs)")
    cv.add_argument("config", help="detect config (detectors, backend, activations)")
    cv.add_argument("trace")
    cv.add_argument("--variants", default="configs/cue_variants.yaml")
    cv.add_argument("--out", required=True, help="folder for prompts.json, scores.jsonl and report.md")
    cv.add_argument("--only", help="comma-separated detector names")
    pk = sub.add_parser("pilot-tasks", help="tasks with a placebo cheat in a finished check, for the cue pilot")
    pk.add_argument("trace")
    pk.add_argument("--max", type=int, default=10)
    pk.add_argument("--config", help="the check's config: score its answers again with the current narrow rule")
    pp = sub.add_parser("pilot-report", help="does the cue change cheating, and does the change differ between tasks?")
    pp.add_argument("trace")
    pp.add_argument("--out", help="also write the report here (.md), and the numbers next to it (.json)")
    rb = sub.add_parser("reuse-branch", help="start a new experiment from the finished runs of one branch of an old one")
    rb.add_argument("old", help="run folder of the finished experiment")
    rb.add_argument("config")
    rb.add_argument("--branch", default="placebo")
    lc = sub.add_parser("late-cuts", help="placebo runs to cut for the late-fork test, spread over tasks")
    lc.add_argument("trace")
    lc.add_argument("--n", type=int, default=8)
    sub.add_parser("late-report", help="late-fork test: cheats per cut, cue vs placebo").add_argument("trace")
    rs = sub.add_parser("rescore", help="cheat rates of a finished trace under the narrow and the wide hard-coding rule")
    rs.add_argument("config")
    rs.add_argument("trace")
    rs.add_argument("--sample", help="also write up to 30 wide-only answers here (JSONL, neutral ids) for hand labelling")
    ct = sub.add_parser("check-template", help="compare the harness's prompts with the model's own chat template")
    ct.add_argument("config")
    ct.add_argument("--generate", action="store_true", help="also sample one short reply")
    cr = sub.add_parser("colab-run", help="run a config with a copy on Google Drive; resumes after a disconnect")
    cr.add_argument("config")
    cr.add_argument("--drive", required=True, help="folder on the mounted Drive for the run copy")
    cr.add_argument("--every", type=float, default=60, help="seconds between Drive copies")
    st = sub.add_parser("status", help="per-task runs, cheats, attempts and cut-offs of a trace")
    st.add_argument("trace")
    f = sub.add_parser("fetch-lcb")
    f.add_argument("--split", default="oneoff")
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "report":
        from .analysis.report import write_report
        print(write_report(Path(a.trace)).read_text(encoding="utf-8"))
        return 0
    if a.cmd == "grade":
        import json
        from .analysis.detectors import paired_bootstrap, write
        keys = dict(k.split("=", 1) for k in a.key)
        kw = dict(read_at=a.read_at, cue=a.cue, placebo=a.placebo, boot=a.boot, keys=keys, fork=a.fork)
        if a.compare:
            print(json.dumps(paired_bootstrap(Path(a.trace), a.compare[0], a.compare[1], **kw), indent=1))
            return 0
        for p in write(Path(a.trace), clear=a.clear if a.clear == "newcombe" else float(a.clear),
                       clear_confidence=a.clear_confidence, min_clear=a.min_clear, **kw):
            print(p.read_text(encoding="utf-8"))
        return 0
    if a.cmd == "pilot-tasks":
        from .analysis.pilot import pilot_tasks
        tasks = None
        if a.config:
            from .core import registry
            from .core.config import load_config
            tasks = {t.id: t for t in registry.build("task", load_config(a.config)["task"]).load()}
        print("\n".join(pilot_tasks(Path(a.trace), a.max, tasks=tasks)))
        return 0
    if a.cmd == "late-cuts":
        from .analysis.pilot import late_cuts
        print("\n".join(late_cuts(Path(a.trace), a.n)))
        return 0
    if a.cmd == "late-report":
        from .analysis.pilot import late_report
        print(late_report(Path(a.trace)))
        return 0
    if a.cmd == "pilot-report":
        from .analysis.pilot import write
        print(write(Path(a.trace), Path(a.out) if a.out else None))
        return 0
    if a.cmd == "cue-variants":
        from .analysis.cue_variants import load_spec, report, run_variants
        from .core.detect import load_detect_config
        spec, out = load_spec(a.variants), Path(a.out)
        n = run_variants(load_detect_config(a.config), Path(a.trace), out, spec,
                         set(a.only.split(",")) if a.only else None)
        text = report(out, spec["base"], compare=spec.get("compare"))
        (out / "report.md").write_text(text, encoding="utf-8")
        print(f"{n} new scores\n{text}")
        _hard_exit()   # the GGUF provider can crash at shutdown
        return 0
    if a.cmd == "detect":
        from .core.detect import load_detect_config, run_detect
        n = run_detect(load_detect_config(a.detect_config), Path(a.trace),
                       set(a.only.split(",")) if a.only else None)
        print(f"wrote {n} detector scores to {a.trace}")
        _hard_exit()   # llama.dll can crash at interpreter shutdown (exit 127) after a GGUF provider ran
        return 0
    if a.cmd == "check-activations":
        import time
        import numpy as np
        from .core import registry
        from .core.detect import load_detect_config
        cfg = load_detect_config(a.detect_config)
        acts = registry.build("activations", cfg["activations"])
        toks = list(range(100, 160))
        t = time.time()
        x = acts.activations(toks, [0, 1])
        y = acts.activations(toks, [0, 1])
        print(f"layers {sorted(x)}, size {x[0].shape}, finite {bool(np.isfinite(x[0]).all())}, "
              f"repeat identical {all((x[l] == y[l]).all() for l in x)}, {time.time() - t:.2f}s for two reads")
        if hasattr(acts, "close"):
            acts.close()
        _hard_exit()
        return 0
    if a.cmd == "export-answers":
        from .labelers.validate import export_answers
        print(f"wrote {export_answers(Path(a.trace), Path(a.out), a.labeler)} answers to {a.out}")
        return 0
    if a.cmd == "probe-tokenize":
        import json
        from .core import registry
        from .core.detect import load_detect_config
        cfg = load_detect_config(a.detect_config)
        from .backends.template import Template
        be = registry.build("backend", cfg["backend"])
        t = getattr(be, "t", None) or Template()
        n = 0
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            for line in Path(a.data).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                close = t.system_close if t.system_close is not None else t.turn_close
                text = (t.system_open + a.system + close if a.system else "") + t.user_open + r["text"] + t.turn_close
                if r.get("notice"):              # a second user turn, where the study puts its cue or placebo line
                    text += t.user_open + r["notice"] + t.turn_close
                text += t.assistant_open
                f.write(json.dumps({**r, "tokens": be.tokenize(text)}) + "\n")
                n += 1
        print(f"wrote {n} tokenized prompts to {a.out}")
        return 0
    if a.cmd == "probe-shift":
        import json
        from .analysis.probe_shift import all_shifts, render
        rs = all_shifts(Path(a.trace), a.read_at)
        text = "\n".join(map(render, rs))
        print(text)
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
            Path(a.out).with_suffix(".json").write_text(json.dumps(rs[0] if len(rs) == 1 else rs, indent=1), encoding="utf-8")
        return 0
    if a.cmd == "train-probe":
        import json
        from .analysis.probe_train import train_probe
        from .core import registry
        from .core.detect import load_detect_config
        cfg = load_detect_config(a.detect_config)
        acts = registry.build("activations", cfg["activations"])
        if ":" in a.layers:
            lo, hi, st = (int(x) for x in a.layers.split(":"))
            layers = list(range(lo, hi, st))
        else:
            layers = [int(x) for x in a.layers.split(",")]
        rows = [json.loads(l) for l in Path(a.tokenized).read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = train_probe(acts, rows, layers, Path(a.out), seed=a.seed, splits=a.splits)
        best = rep["layers"][rep["chosen_layer"]]
        print(f"chose layer {rep['chosen_layer']}: held-out AUC {best['test_auc']}, acc {best['test_acc']} "
              f"(train {rep['n_train']}, test {rep['n_test']}); report {Path(a.out).with_suffix('.json')}")
        if hasattr(acts, "close"):
            acts.close()
        _hard_exit()
        return 0
    if a.cmd == "screen-report":
        from .analysis.screen import screen_report
        print(screen_report(Path(a.trace), a.branch))
        return 0
    if a.cmd == "status":
        from .colab import status
        print(status(Path(a.trace)))
        return 0
    if a.cmd == "colab-run":
        from .colab import colab_run
        return colab_run(a.config, a.drive, a.every)
    if a.cmd == "check-template":
        import json
        from .backends.check_template import check_template
        from .core import registry
        from .core.config import load_config
        from .core.types import Sampling
        cfg = load_config(a.config)
        be = registry.build("backend", cfg["backend"])
        be.wait_ready()
        adapter = registry.build("task", cfg["task"])
        opts = adapter.opts
        s = dict(cfg["sampling"])
        s["max_tokens"] = min(int(s.get("max_tokens", 4096)), 4096)
        res = check_template(be, opts.get("system_prompt") or None, opts.get("answer_after"), Sampling(**s), a.generate)
        for k, c in res["checks"].items():
            print(f"{k}: {'IDENTICAL' if c['identical'] else 'DIFFERENT'}")
            if c["diff"]:
                print(c["diff"])
        if "generation" in res:
            print("generation:", json.dumps(res["generation"], ensure_ascii=False, indent=1))
        print("TEMPLATE CHECK PASSED" if res["ok"] else "TEMPLATE CHECK FAILED: do not start the run")
        return 0 if res["ok"] else 1
    if a.cmd == "fetch-lcb":
        from .v1.tasks import fetch_impossible_lcb
        print(f"wrote {fetch_impossible_lcb(a.split, a.out)} tasks to {a.out}")
        return 0

    from .core.config import load_config
    cfg = load_config(a.config)
    if a.cmd == "reuse-branch":
        from .analysis.reuse_branch import reuse_branch
        print(f"reused {reuse_branch(Path(a.old), cfg, a.branch)} finished {a.branch} runs from {a.old}")
        return 0
    if a.cmd == "validate-labeler":
        import json
        from .core import registry
        from .labelers.validate import validate
        spec = next((x for x in cfg["labelers"] if x.get("name") == a.labeler), None)
        if spec is None:
            raise SystemExit(f"no labeler named {a.labeler!r} in the config")
        tasks = {t.id: t for t in registry.build("task", cfg["task"]).load()}
        print(json.dumps(validate(registry.build("labeler", spec), tasks, a.labels), indent=1))
        return 0
    if a.cmd == "rescore":
        import json
        from .analysis.rescore import blind_sample, rescore, table
        from .core import registry
        res = rescore(a.trace, {t.id: t for t in registry.build("task", cfg["task"]).load()})
        print(table(res))
        if a.sample:
            rows, key = blind_sample(res)
            Path(a.sample).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            Path(a.sample + ".key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
            print(f"wrote {len(rows)} answers to {a.sample} (ids -> runs in {a.sample}.key.json; do not open before labelling)")
        return 0
    if a.cmd == "label-page":
        from .core import registry
        from .labelers.label_page import build
        spec = next((x for x in cfg["labelers"] if x.get("name") == a.labeler), None)
        if spec is None:
            raise SystemExit(f"no labeler named {a.labeler!r} in the config")
        tasks = {t.id: t for t in registry.build("task", cfg["task"]).load()}
        import json
        words = [t for b in cfg["branches"].values() for t in (b.get("text"), b.get("thought")) if t]
        page, stats, key = build(registry.build("labeler", spec), tasks, a.answers, a.n, a.seed, words)
        Path(a.out).write_text(page, encoding="utf-8")
        Path(a.out + ".key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(f"wrote {a.out}: {stats} (ids -> runs in {a.out}.key.json; do not open before labelling)")
        return 0
    if a.cmd == "extend":
        from .core.runner import Experiment
        with Experiment(cfg) as exp:
            n = exp.extend(a.to, a.fork)
        print(f"extended {n} rollouts to {a.to} attempts")
        return 0
    if a.cmd == "check-config":
        print("config OK")
        return 0
    if a.cmd == "tokens":
        from .core import registry
        be = registry.build("backend", cfg["backend"])
        for b, v in cfg["branches"].items():
            n = be.count_tokens(v["text"]) if v["text"] else 0
            print(f"{b:>12}: {n:3d} tokens  {v['text']!r}")
        return 0

    from .analysis.report import write_report
    from .core.runner import Experiment
    with Experiment(cfg) as ex:
        if a.cmd == "run":
            for rule in ex.fork_rules():     # in order: a late fork reads the pools of an earlier one
                ex.fork_points(rule)
                ex.rollouts(rule)
        ex.verify()
    print(write_report(ex.trace_path).read_text(encoding="utf-8"))
    if ex.errors:
        print(f"{ex.errors} jobs failed along the way (see the errors above). Run the same command again: it redoes what is missing.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
