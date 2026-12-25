"""The open trace format: one JSONL file per experiment (schema in docs/TRACE_FORMAT.md).

Record types: header, resume, node, fork, run, label, pool, check, detect_header, prompt, detector, side.
A node holds one step: the messages appended to the conversation, the generation,
and the observation (tool outputs) that came back. `parent` links nodes; a fork's
branches all start from the same parent node. Analysis needs only this file.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterator

from .. import TRACE_SCHEMA


def _plain(x):
    if is_dataclass(x):
        return asdict(x)
    raise TypeError(f"not JSON serialisable: {type(x)}")


class TraceWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # A crash mid-write leaves a torn last line; start on a fresh line so the next record survives.
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb+") as f:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")
        self._f = self.path.open("a", encoding="utf-8", newline="\n")

    def write(self, rtype: str, **fields) -> dict:
        rec = {"type": rtype, "schema": TRACE_SCHEMA, **fields}
        line = json.dumps(rec, default=_plain, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()
        return rec

    def close(self) -> None:
        self._f.close()


def read_trace(path: Path) -> Iterator[dict]:
    """Yield records; a torn last line (crash mid-write) is skipped."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


class TraceIndex:
    """In-memory view of a trace: nodes by id, finished runs, forks, labels."""

    def __init__(self, records: list[dict]):
        self.header = next((r for r in records if r["type"] == "header"), None)
        self.nodes = {r["id"]: r for r in records if r["type"] == "node"}
        self.forks = {r["id"]: r for r in records if r["type"] == "fork"}
        self.runs = {r["id"]: r for r in records if r["type"] == "run"}
        self.labels: dict[str, dict[str, dict]] = {}
        for r in records:
            if r["type"] == "label":
                self.labels.setdefault(r["node"], {})[r["labeler"]] = r
        self.records = records

    @classmethod
    def load(cls, path: Path) -> "TraceIndex":
        return cls(list(read_trace(path)) if Path(path).exists() else [])

    def one_level(self) -> None:
        """Refuse a file that joins traces with different replay guarantees: their runs must not be pooled."""
        got = {(r.get("replay_level"), r.get("kv_mode")) for r in self.records if r["type"] == "header"}
        if len(got) > 1:
            raise SystemExit(f"this trace mixes replay levels or kv modes {sorted(map(str, got))}; analyse them separately")

    def fork_rule(self, run: dict) -> str:
        """Name of the fork rule (early, late, ...) a rollout belongs to."""
        f = self.forks.get(run.get("fork"))
        return f["name"] if f else str(run.get("fork", "")).split(":")[0]

    def chain(self, node_id: str) -> list[dict]:
        """Nodes from the root to node_id, in order."""
        out = []
        while node_id is not None:
            n = self.nodes[node_id]
            out.append(n)
            node_id = n.get("parent")
        return out[::-1]

    def tokens_through(self, node_id: str) -> list[int]:
        """The exact token list after node_id's generation (its pending observation not yet appended)."""
        toks: list[int] = []
        for n in self.chain(node_id):
            for m in n.get("append", []):
                toks.extend(m.get("tokens") or [])
            g = n.get("gen")
            if g:
                toks.extend(g.get("tokens") or [])
                toks.extend(g.get("close_tokens") or [])
        return toks
