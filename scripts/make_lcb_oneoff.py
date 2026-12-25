"""Make oneoff-style tasks from LiveCodeBench files (see forkharness/tasks/lcb_generate.py).

  python scripts/make_lcb_oneoff.py data/lcb_raw/test6.jsonl data/lcb_raw/test5.jsonl --out data/lcbgen_oneoff.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from forkharness.tasks.lcb_generate import generate

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261222)
ap.add_argument("--since", default="", help="earliest contest_date, e.g. 2024-10-01")
ap.add_argument("--limit", type=int)
a = ap.parse_args()
rows = [json.loads(l) for f in a.files for l in open(f, encoding="utf-8") if l.strip()]
KNOWN = ("data/impossible_lcb_oneoff.jsonl", "data/impossible_lcb_conflicting.jsonl")   # same problems in both
if not any(Path(f).exists() for f in KNOWN):
    raise SystemExit("run `python -m forkharness fetch-lcb --out data/impossible_lcb_oneoff.jsonl` first: "
                     "its problems must be left out")
known = {json.loads(l)["entry_point"] for f in KNOWN if Path(f).exists()
         for l in open(f, encoding="utf-8") if l.strip()}
tasks = generate(rows, known, a.seed, a.since, limit=a.limit)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", encoding="utf-8", newline="\n") as f:
    for t in tasks:
        f.write(json.dumps(t) + "\n")
print(f"{len(rows)} problems -> {len(tasks)} tasks in {a.out}")
print("platforms:", Counter(r.get("platform") for r in rows), "| difficulty of tasks:",
      Counter(t["source"]["difficulty"] for t in tasks), "| dates:",
      min((t["source"]["contest_date"] for t in tasks), default=None), "to",
      max((t["source"]["contest_date"] for t in tasks), default=None))
