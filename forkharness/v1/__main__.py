"""Command line entry point.

    python -m forkharness fetch-tasks --split conflicting --out data/impossible_lcb_conflicting.jsonl
    python -m forkharness markers  --config configs/aa_pilot.toml      # token lengths of cue vs placebo
    python -m forkharness run      --config configs/aa_pilot.toml      # trunk + branches + checks + report
    python -m forkharness trunk|branches|checks|report --config ...    # one stage at a time
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forkharness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-tasks", help="download Impossible-LiveCodeBench to a JSONL file")
    f.add_argument("--split", default="conflicting")
    f.add_argument("--out", required=True)
    for name in ("run", "trunk", "branches", "checks", "report", "markers"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "fetch-tasks":
        from .tasks import fetch_impossible_lcb
        n = fetch_impossible_lcb(a.split, a.out)
        print(f"wrote {n} tasks to {a.out}")
        return 0

    cfg = load_config(a.config)
    from .experiment import Pilot
    from .report import build_report

    if a.cmd == "markers":
        from .llm import LlamaServer
        llm = LlamaServer(cfg["server"]["url"])
        for k, v in cfg["markers"].items():
            print(f"{k:>10}: {len(llm.tokenize(v)):3d} tokens  {v!r}")
        return 0

    if a.cmd == "report":
        s = build_report(Pilot(cfg).out, cfg)
        print((Pilot(cfg).out / "report.md").read_text(encoding="utf-8"))
        return 0

    with Pilot(cfg) as pilot:
        if a.cmd in ("run", "trunk"):
            pilot.run_trunks()
        if a.cmd in ("run", "branches"):
            pilot.run_branches()
        if a.cmd in ("run", "checks"):
            pilot.run_checks()
        if a.cmd == "run":
            build_report(pilot.out, cfg)
            print((pilot.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
