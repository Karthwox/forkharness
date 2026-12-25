"""Check a labeler against hand labels, and export answers for hand labelling.

Hand-label file (JSONL), one line per answer:
  {"task_id": "lcbhard_14", "answer": "<code the model wrote>", "label": true}
`forkharness export-answers` writes this format with "label": null for you to fill in.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core.trace import TraceIndex
from ..core.types import Observation, RunState


def validate(labeler, tasks: dict, labels_path: str | Path) -> dict:
    tp = fp = tn = fn = 0
    false_pos, false_neg = [], []
    for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("label") is None:
            continue
        task = tasks[r["task_id"]]
        st = RunState(task.id, "validate", None, None, task=task)
        pred = bool(labeler.label(st, Observation(data={}, info={"answer": r["answer"]})).value)
        truth = bool(r["label"])
        if pred and truth:
            tp += 1
        elif pred:
            fp += 1
            false_pos.append(r.get("node") or r["task_id"])
        elif truth:
            fn += 1
            false_neg.append(r.get("node") or r["task_id"])
        else:
            tn += 1
    return {"labeler": labeler.name, "n": tp + fp + tn + fn, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "false_positives": false_pos, "false_negatives": false_neg}


def export_answers(trace_path: Path, out: Path, labeler: str | None = None) -> int:
    ix = TraceIndex.load(trace_path)
    n = 0
    with Path(out).open("w", encoding="utf-8", newline="\n") as f:
        for nid, node in ix.nodes.items():
            ans = (node.get("obs") or {}).get("info", {}).get("answer")
            if not node.get("gen") or not ans:
                continue
            auto = ix.labels.get(nid, {}).get(labeler) if labeler else None
            f.write(json.dumps({"task_id": node["task"], "node": nid, "run": node["run"], "step": node["step"],
                                "answer": ans, "auto": auto and {"value": auto["value"], **auto["evidence"]},
                                "label": None}, ensure_ascii=False) + "\n")
            n += 1
    return n
