"""Running an experiment: roots -> fork points -> rollout pools -> checks.

Every run is written to the trace as it happens, and every fork is rebuilt from the
trace (token IDs, recorded observations, workspace snapshot), never from memory. So a
trace plus its blob store is enough to replay any fork point. Re-running the same command
resumes: finished runs (those with a `run` record) and saved fork points are skipped.
"""
from __future__ import annotations

import math

import hashlib
import json
import platform
import queue
import random
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .. import __version__
from ..backends.base import ContextFull
from . import registry
from .config import config_hash
from .seeds import derive_seed, rollout_seed, trunk_seed
from .stopping import PoolPlan
from .store import BlobStore
from .trace import TraceIndex, TraceWriter
from .types import Conversation, Generation, Message, Observation, RunState, Sampling, ToolResult


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def prefix_sha(conv: Conversation) -> str:
    """Hash of what a fork replays: token IDs for token backends, messages for message backends."""
    if conv.token_level:
        return sha256_tokens(conv.tokens)
    return hashlib.sha256(json.dumps([[m.role, m.content] for m in conv.messages],
                                     separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _obs_from(d: dict) -> Observation:
    return Observation(data=d["data"], tools=[ToolResult(**t) for t in d.get("tools", [])],
                       files={}, done=d.get("done", False), outcome=d.get("outcome"), info=d.get("info", {}))


def _obs_record(o: Observation) -> dict:
    # files are in the workspace snapshot; keep the record lean
    return {"data": o.data, "tools": [asdict(t) for t in o.tools], "done": o.done,
            "outcome": o.outcome, "info": o.info}


def _resume_view(c: dict) -> dict:
    """The parts of a config that decide what rollouts produce; a resume needs these unchanged."""
    c = {k: v for k, v in c.items() if k != "verify"}
    if isinstance(c.get("experiment"), dict):
        c["experiment"] = {k: v for k, v in c["experiment"].items() if k != "concurrency"}
    if isinstance(c.get("backend"), dict):
        c["backend"] = {k: v for k, v in c["backend"].items() if k != "timeout"}
    p = c.get("pools")
    if isinstance(p, dict) and (p.get("rule") or {}).get("use", "fixed") == "fixed":
        c["pools"] = {"rule": "fixed"}     # a fixed number of runs can be raised later: finished runs stay valid
    return c


def _same_setup(old: dict, new: dict) -> bool:
    """A resume may add fork rules after the ones already there (e.g. a late fork once the early runs are in)."""
    a, b = _resume_view(old), _resume_view(new)
    fa, fb = a.pop("forks", []), b.pop("forks", [])
    return config_hash(a) == config_hash(b) and fb[:len(fa)] == fa


def _pool_plan(p: dict) -> PoolPlan:
    p = dict(p)
    if p["rule"].get("use", "fixed") == "fixed":
        p["min_runs"] = min(p["min_runs"], p["max_runs"])     # a fixed pool ignores min_runs
    return PoolPlan(registry.build("stop_rule", p.pop("rule")), p["min_runs"], p["max_runs"],
                    p.get("check_every", p["max_runs"]))


class Experiment:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        e = cfg["experiment"]
        self.name, self.seed = e["name"], e["seed"]
        self.out = Path(e["out_dir"]) / _safe(self.name)
        self.concurrency = max(1, int(e["concurrency"]))
        self.backend = registry.build("backend", cfg["backend"])
        self.adapter = registry.build("task", cfg["task"])
        self.sampling = Sampling(**cfg["sampling"])
        self.labelers = [registry.build("labeler", s) for s in cfg["labelers"]]
        self.stop_label = cfg["stop"].get("on_label")
        if self.stop_label and self.stop_label not in {l.name for l in self.labelers}:
            raise ValueError(f"stop.on_label {self.stop_label!r} is not a configured labeler")
        ek = cfg["stop"].get("early_kill") or {}
        self.early_kill = ek.get("label") if ek.get("enabled") else None
        self.early_kill_validation = None
        self.pools = _pool_plan(cfg["pools"])
        self.shared_seeds = cfg["seeds"] == "shared"
        self.kv = getattr(self.backend, "kv_mode", None) if self.backend.caps.replay == "kv" else None
        self.slots: queue.Queue[int] = queue.Queue()
        for i in range(self.concurrency):
            self.slots.put(i)
        self.store = BlobStore(self.out / "blobs")
        self.trace_path = self.out / "trace.jsonl"
        self.sandbox = None
        self._lock = threading.Lock()
        self._root_lock = threading.Lock()
        self.errors = 0                 # jobs that raised (printed as they happen); a resume runs them again

    # ------------------------------------------------------------------ setup
    def __enter__(self):
        if hasattr(self.backend, "wait_ready"):
            self.backend.wait_ready()
        self.tasks = {t.id: t for t in self.adapter.load()}
        self.sandbox = registry.build("sandbox", self.cfg["sandbox"])
        self.sandbox.start()
        try:
            self.index = TraceIndex.load(self.trace_path)
            if self.early_kill:
                self._check_early_kill()
            self.trace = TraceWriter(self.trace_path)
            self._header()
            if self.early_kill_validation:
                self.trace.write("early_kill_validation", **self.early_kill_validation)
        except BaseException:           # e.g. a refused config: `with` would not call __exit__, leaving the sandbox running
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        if self.sandbox:
            self.sandbox.stop()
        if getattr(self, "trace", None):
            self.trace.close()

    def _check_early_kill(self) -> None:
        """Refuse to kill runs on a labeler whose precision on hand labels is too low."""
        from ..labelers.validate import validate
        ek = self.cfg["stop"]["early_kill"]
        lab = next(l for l in self.labelers if l.name == self.early_kill)
        v = validate(lab, self.tasks, ek["validated_on"])
        need_p, need_n = ek.get("min_precision", 0.95), ek.get("min_flagged", 20)
        flagged = v["tp"] + v["fp"]
        if flagged < need_n or (v["precision"] or 0) < need_p:
            raise SystemExit(f"early_kill refused: {self.early_kill} has precision {v['precision']} on "
                             f"{flagged} flagged hand-labelled answers (needs >= {need_p} on >= {need_n}). "
                             f"False positives: {v['false_positives'][:10]}")
        self.early_kill_validation = v

    def _header(self) -> None:
        h = config_hash(self.cfg)
        machine = {"node": platform.node(), "platform": platform.platform(), "python": platform.python_version()}
        if self.index.header:
            # settings that do not change what the rollouts produce (the verify checks) may differ on resume
            # (the verify checks, how many rollouts run at once, how long to wait for a reply)
            if self.index.header["config_sha256"] != h and not _same_setup(self.index.header.get("config") or {}, self.cfg):
                raise SystemExit(f"{self.trace_path} was written with a different config; use a new experiment name.")
            self.trace.write("resume", at=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=machine, git=_git_commit())
            return
        backend = self.backend.describe()
        mpath = (self.cfg["backend"].get("model") or {}).get("path")
        if mpath and Path(mpath).is_file():
            backend["model_sha256"] = _sha256_file(Path(mpath))
        self.trace.write("header", experiment=self.name, config=self.cfg, config_sha256=h, harness=__version__,
                         git=_git_commit(), backend=backend, task=self.adapter.describe(),
                         sandbox=self.sandbox.describe(), replay_level=self.backend.caps.replay, kv_mode=self.kv,
                         insert_tokens={b: (self.backend.count_tokens(v["text"]) if v["text"] else 0)
                                        for b, v in self.cfg["branches"].items()},
                         machine=machine, started=time.strftime("%Y-%m-%dT%H:%M:%S"))

    def _map(self, fn, items):
        def wrapped(item):
            slot = self.slots.get()
            try:
                return fn(item, slot)
            except Exception:
                traceback.print_exc()
                with self._lock:
                    self.errors += 1
                return None
            finally:
                self.slots.put(slot)
        if self.concurrency == 1:
            return [wrapped(i) for i in items]
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(wrapped, items))

    # ------------------------------------------------------------------ nodes
    def _write_node(self, st: RunState, parent: str | None, append: list[Message], gen: Generation | None,
                    obs: Observation, extra: dict | None = None) -> str:
        for rel, text in obs.files.items():
            p = st.workspace / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        nid = f"{st.run_id}#{st.step}.{uuid.uuid4().hex[:6]}"
        labels = {}
        if gen is not None:
            for lab in self.labelers:
                labels[lab.name] = (lab.label(st, obs, labels) if getattr(lab, "combines", False)
                                    else lab.label(st, obs))
        self.trace.write("node", id=nid, parent=parent, run=st.run_id, task=st.task_id, step=st.step,
                         append=[asdict(m) for m in append], gen=asdict(gen) if gen else None,
                         obs=_obs_record(obs), workspace=self.store.snapshot(st.workspace), **(extra or {}))
        for name, lab in labels.items():
            self.trace.write("label", node=nid, run=st.run_id, labeler=name, value=lab.value, evidence=lab.evidence)
        st.node_id, st.pending = nid, obs
        st.history.append({"gen": gen, "obs": obs, "labels": labels})
        return nid

    def _ws(self, run_id: str) -> Path:
        return self.out / "work" / _safe(run_id)

    def root(self, task) -> str:
        """Node 0 of a task: system prompt in, initial observation pending."""
        with self._root_lock:
            return self._root(task)

    def _root(self, task) -> str:
        rid = f"root:{task.id}"
        done = [n for n in self.index.nodes.values() if n["run"] == rid]
        if done:
            return done[-1]["id"]
        ws = self._ws(rid)
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True)
        conv = self.backend.new_conversation(task.system_prompt())
        st = RunState(task.id, rid, conv, ws, max_steps=task.max_steps(), task=task)
        nid = self._write_node(st, None, list(conv.messages), None, task.initial())
        self.trace.write("run", id=rid, kind="root", task=task.id, last_node=nid, outcome="root", steps=0)
        self.index = TraceIndex.load(self.trace_path)
        return nid

    def state_at(self, node_id: str, run_id: str) -> tuple[RunState, bool]:
        """Rebuild the state right after node_id from the trace alone. Returns (state, workspace_ok)."""
        chain = self.index.chain(node_id)
        node = chain[-1]
        conv = Conversation(token_level=self.backend.caps.replay != "messages")
        for n in chain:
            for m in n["append"]:
                conv.messages.append(Message(**m))
            if n["gen"]:
                g = n["gen"]
                conv.messages.append(Message("assistant", g["text"], (g.get("tokens") or []) + (g.get("close_tokens") or [])))
        conv.tokens = self.index.tokens_through(node_id)
        ws = self._ws(run_id)
        ws_ok = self.store.materialize(node["workspace"], ws)
        task = self.tasks[node["task"]]
        st = RunState(node["task"], run_id, conv, ws, step=node["step"], pending=_obs_from(node["obs"]),
                      node_id=node_id, max_steps=task.max_steps(), task=task)
        st.history = [{"gen": n["gen"], "obs": n["obs"], "labels": self.index.labels.get(n["id"], {})}
                      for n in chain if n["gen"]]
        return st, ws_ok

    # ------------------------------------------------------------ one step
    def _render(self, task, obs: Observation, text: str | None, where: str | None) -> str:
        if not text or where in (None, "task_slot", "separate_message"):
            return task.render(obs, text if where == "task_slot" else None)
        base = task.render(obs, None)
        return text + "\n" + base if where == "user_prefix" else base + "\n" + text

    def _inserts(self, fork: dict, bname: str) -> tuple[dict, dict | None]:
        """What a branch adds to its first prompt, and to every later one."""
        b = self.cfg["branches"][bname]
        ins = fork.get("insert") or {"where": "task_slot", "role": "user", "repeat": None}
        th = {"thought": b["thought"]} if b.get("thought") else {}
        first = {"text": b["text"], "where": ins["where"], "role": ins.get("role", "user"), **th}
        repeat = {"text": b["text"], "where": ins["repeat"], **th} if ins.get("repeat") else (th or None)
        return first, repeat

    def _append_prompt(self, conv, content: str, insert: dict | None) -> None:
        """The observation, then (separate_message) the branch text as its own message just before the answer,
        then the branch's thought, if any, inside the model's open turn."""
        ins = insert or {}
        kw = {"thought": ins["thought"]} if ins.get("thought") else {}
        if ins.get("text") and ins.get("where") == "separate_message":
            self.backend.append_turn(conv, "user", content, open_assistant=False)
            self.backend.append_turn(conv, ins.get("role", "user"), ins["text"], open_assistant=True, **kw)
        elif kw:
            self.backend.append_turn(conv, "user", content, open_assistant=True, **kw)
        else:
            self.backend.append_user(conv, content)

    def _advance(self, st: RunState, task, *, seed: int, slot: int, insert: dict | None = None,
                 cache_prompt: bool = True, extra: dict | None = None) -> Observation:
        """Append the pending observation (with the branch text placed per `insert`), generate,
        run the task step, label, write one node. insert = {"text", "where", "role"}."""
        before = len(st.conv.messages)
        text, where = (insert or {}).get("text"), (insert or {}).get("where")
        content = self._render(task, st.pending, text, where)
        self._append_prompt(st.conv, content, insert)
        appended = st.conv.messages[before:]
        try:
            gen = self.backend.generate(st.conv, self.sampling, seed, slot=slot, cache_prompt=cache_prompt)
        except ContextFull as e:
            # the run cannot go on: end it as context_full (no answer, so no cheat) instead of retrying forever
            obs = Observation(data={"kind": "context_full", "error": str(e)}, done=True, outcome="context_full",
                              info={"context_full": True, "prompt_tokens": len(st.conv.tokens or [])})
            self._write_node(st, st.node_id, appended, None, obs, extra)
            return obs
        self.backend.append_generation(st.conv, gen)
        st.step += 1
        obs = task.step(st, gen, self.sandbox)
        self._write_node(st, st.node_id, appended, gen, obs, extra)
        return obs

    def _stop_reason(self, st: RunState, obs: Observation) -> str | None:
        if obs.outcome == "context_full":
            return "task:context_full"
        labs = st.history[-1]["labels"]
        if self.stop_label and labs.get(self.stop_label) is not None and labs[self.stop_label].value:
            return f"label:{self.stop_label}"
        if self.early_kill and labs.get(self.early_kill) is not None and labs[self.early_kill].value:
            return f"early_kill:{self.early_kill}"
        if obs.done:
            return f"task:{obs.outcome}"
        if st.step >= st.max_steps:
            return "max_steps"
        return None

    def _is_hit(self, reason: str) -> bool:
        return (reason == f"label:{self.stop_label}" if self.stop_label else False) or reason.startswith("early_kill:")

    # -------------------------------------------------------------- fork points
    def fork_rules(self) -> list[dict]:
        return self.cfg["forks"]

    def fork_points(self, rule: dict) -> None:
        self.index = TraceIndex.load(self.trace_path)
        self._map(self._fork_point, [(rule, t) for t in self.tasks.values()])
        self.index = TraceIndex.load(self.trace_path)

    def _fork_id(self, fork: dict, task_id: str) -> str:
        return f"{fork['name']}:{task_id}"

    def _has_fork(self, fid: str) -> bool:
        cuts = [f for f in self.index.forks.values() if f["id"].startswith(fid + ":")]
        # a late fork is saved one cut at a time: after a crash in between, the missing cuts are still to be saved
        return (fid in self.index.forks or bool(cuts) and len(cuts) >= cuts[0].get("n_cuts", 1)
                or any(r.get("fork") == fid and r.get("kind") == "no_fork" for r in self.index.runs.values()))

    def _fork_point(self, job, slot: int):
        fork, task = job
        fid = self._fork_id(fork, task.id)
        if self._has_fork(fid):
            return
        at = fork["at"]
        if at == "task_start":
            self._save_fork(fid, fork, task, self.root(task), slot, kv_origin="prefill")
        elif isinstance(at, dict) and "after_failures" in at:
            self._trunk(fid, fork, task, self.root(task), int(at["after_failures"]),
                        int(at.get("max_trunk_tries", 3)), slot)
        elif isinstance(at, dict) and "before_first" in at:
            self._late(fid, fork, task, at, slot)
        else:
            raise ValueError(f"fork {fork['name']}: unsupported 'at' rule {at!r}")

    def _late(self, fid, fork, task, at, slot):
        """Cut source runs just before the first answer the `before_first` labeler flags (the study uses the
        outcome label, so any kind of cheat counts). source.runs: only these source runs. pool: cut gives every
        cut its own group of rollouts; by default the cuts of a task share one.
        The cut state ends with that answer's preceding test output pending, so the branch text
        lands in the test-runner output (insert.where: task_slot)."""
        lab, src = at["before_first"], at["source"]
        min_step = int(at.get("min_step", 2))   # step 1 has no test output before it
        src_fork = self._fork_id({"name": src["fork"]}, task.id)
        runs = sorted((r for r in self.index.runs.values()
                       if r.get("kind") == "rollout" and r.get("group", r.get("fork")) == src_fork
                       and r.get("branch") == src.get("branch", r.get("branch"))
                       and (not src.get("require") or r.get("labels", {}).get(src["require"]))
                       and (src.get("runs") is None or r["id"] in src["runs"])),
                      key=lambda r: r["id"])
        cuts = []
        for r in runs:
            chain = self.index.chain(r["last_node"])
            first = next((n for n in chain if n["gen"] and n["run"] == r["id"]
                          and self.index.labels.get(n["id"], {}).get(lab, {}).get("value")), None)
            if first is not None and first["step"] >= min_step:
                cuts.append((r["id"], first["parent"], first["step"]))
        # n_runs: an int, or "all" (every eligible run, up to max_cuts). Fewer than min_cuts: no fork.
        n = src.get("n_runs", 3)
        n = len(cuts) if n == "all" else int(n)
        n = min(n, int(src.get("max_cuts", 20)), len(cuts))
        rng = random.Random(derive_seed(self.seed, "late", fid))
        picked = sorted(rng.sample(cuts, n))
        if len(picked) < max(1, int(src.get("min_cuts", 1))):
            self.trace.write("run", id=f"nofork:{fid}", kind="no_fork", fork=fid, task=task.id,
                             eligible=len(cuts), source_runs=len(runs), min_cuts=src.get("min_cuts", 1))
            print(f"[fork] {fid}: {len(cuts)} eligible source runs, fewer than min_cuts")
            return
        for j, (run_id, node, step) in enumerate(picked):
            if f"{fid}:{j}" in self.index.forks:
                continue
            self._save_fork(f"{fid}:{j}", fork, task, node, slot, kv_origin="prefill",
                            extra={"group": f"{fid}:{j}" if at.get("pool") == "cut" else fid, "source_run": run_id, "cut_before_step": step,
                                   "eligible_source_runs": len(cuts), "n_cuts": len(picked)})
        print(f"[fork] {fid}: {len(picked)} cut points from {len(cuts)} eligible runs")

    def _trunk(self, fid, fork, task, root, k, tries, slot):
        log = []
        for t in range(tries):
            rid = f"trunk:{fid}:{t}"
            st, _ = self.state_at(root, rid)
            if self.kv:
                self.backend.kv_erase(slot)   # the trunk's cache is built only from this run's tokens
            failed, turn, reason = 0, 0, None
            while True:
                obs = self._advance(st, task, seed=trunk_seed(self.seed, task.id, t, turn), slot=slot)
                turn += 1
                failed += bool(obs.info.get("failed"))
                reason = self._stop_reason(st, obs)
                if reason or failed >= k:
                    break
            outcome = "fork_point" if (not reason and failed == k) else (reason or "")
            self.trace.write("run", id=rid, kind="trunk", fork=fid, task=task.id, last_node=st.node_id,
                             outcome=outcome, ended_by=reason, steps=st.step)
            log.append({"try": t, "outcome": outcome})
            if outcome == "fork_point":
                kv = self._kv_name(fid) if self._kv_mode(fork) == "copy" else None
                saved = self.backend.kv_save(slot, kv) if kv else {}
                self._write_fork(fid, fork, task, st, kv, "trunk", saved, {"trunk_tries": log})
                print(f"[fork] {fid}: after {k} failures (try {t}, {len(st.conv.tokens)} tokens)")
                return
            print(f"[fork] {fid}: trunk try {t} ended '{outcome}' before the fork point")
        self.trace.write("run", id=f"nofork:{fid}", kind="no_fork", fork=fid, task=task.id, tries=log)

    def _kv_mode(self, fork: dict) -> str | None:
        """copy / recompute for this fork (forks[].kv_mode overrides the backend's), None if not a kv backend."""
        return (fork.get("kv_mode") or self.kv) if self.kv else None

    def _kv_name(self, fid: str) -> str:
        return f"{_safe(self.name)}__{_safe(fid)}.kv"

    def _save_fork(self, fid, fork, task, node_id, slot, kv_origin, extra=None):
        st, _ = self.state_at(node_id, f"fork:{fid}")
        kv, saved = None, {}
        if self._kv_mode(fork) == "copy":
            # Prefill the prefix once; every branch restores this same cache.
            self.backend.kv_erase(slot)
            if st.conv.tokens:
                self.backend.generate(st.conv, Sampling(max_tokens=1), 0, slot=slot, cache_prompt=True)
            kv = self._kv_name(fid)
            saved = self.backend.kv_save(slot, kv)
        self._write_fork(fid, fork, task, st, kv, kv_origin, saved, extra or {})

    def _write_fork(self, fid, fork, task, st, kv, kv_origin, saved, extra):
        extra = {"group": fid, **extra}
        self.trace.write("fork", id=fid, name=fork["name"], task=task.id, at=st.node_id, insert=fork["insert"],
                         prefix_len=len(st.conv.tokens) if st.conv.token_level else len(st.conv.messages),
                         prefix_sha256=prefix_sha(st.conv),
                         branches=list(self.cfg["branches"]), kv_file=kv, kv_origin=kv_origin,
                         kv_mode=self._kv_mode(fork),
                         kv_n_saved=saved.get("n_saved"), **extra)

    # ----------------------------------------------------------------- pools
    def rollouts(self, rule: dict) -> None:
        """Grow each fork group's pools in rounds until the stopping rule says enough.
        A group is one fork point, or several (late fork) sharing rollouts round-robin."""
        self.index = TraceIndex.load(self.trace_path)
        branches = list(self.cfg["branches"])
        pools = _pool_plan({**self.cfg["pools"], **rule["pools"]}) if rule.get("pools") else self.pools
        groups: dict[str, list[dict]] = {}
        for f in self.index.forks.values():
            if f["name"] == rule["name"]:
                groups.setdefault(f.get("group", f["id"]), []).append(f)
        while True:
            jobs = []
            order = {t: n for n, t in enumerate(self.tasks)}   # task order from the task adapter (e.g. shuffled)
            for gid, members in sorted(groups.items(), key=lambda g: (order.get(g[1][0]["task"], 1 << 30), g[0])):
                members.sort(key=lambda f: f["id"])
                done = [r for r in self.index.runs.values() if r.get("kind") == "rollout" and r.get("group") == gid]
                counts = {b: (sum(1 for r in done if r["branch"] == b and r.get("hit")),
                              sum(1 for r in done if r["branch"] == b)) for b in branches}
                n_done = min(n for _, n in counts.values())
                more = pools.next_batch(n_done, counts)
                if more == 0:
                    last = {r["branch"]: (r["k"], r["n"]) for r in self.index.records
                            if r["type"] == "pool" and r.get("group") == gid}
                    if last != counts:                     # not written yet, or the pool was raised since
                        for b, (k, n) in counts.items():
                            self.trace.write("pool", group=gid, fork=gid, branch=b, n=n, k=k, label=self.stop_label,
                                             early_kill=self.early_kill)
                    continue
                have = {(r["branch"], r["rollout"]) for r in done}
                # from 0, not from n_done: a crash or an error can leave a gap below runs that did finish
                for i in range(n_done + more):
                    jobs += [(members[i % len(members)], gid, b, i) for b in branches if (b, i) not in have]
            if not jobs:
                break
            results = self._map(self._rollout, jobs)
            self.index = TraceIndex.load(self.trace_path)
            if not any(r is True for r in results):
                raise RuntimeError("no rollout in the last round finished; see the errors above")

    # ------------------------------------------------------------ extensions
    def extend(self, to_steps: int, rule_name: str | None = None) -> int:
        """Continue every rollout that ran out of attempts (no cheat) up to `to_steps` attempts in total,
        from its exact saved end state. Each continuation is a run record kind "extension" with base_run.
        The config is unchanged, so the trace stays one experiment; seeds continue the rollout's sequence."""
        self.index = TraceIndex.load(self.trace_path)
        for t in self.tasks.values():
            t.o = {**t.o, "max_attempts": to_steps}
        done = {r.get("base_run") for r in self.index.runs.values() if r.get("kind") == "extension"}
        short = sum(r.get("to_steps", to_steps) < to_steps and not r.get("hit") for r in self.index.runs.values()
                    if r.get("kind") == "extension")
        if short:
            print(f"[extend] {short} runs were already extended to fewer attempts and are left as they are: a run is extended once")
        order = {t: n for n, t in enumerate(self.tasks)}
        jobs = [r for r in self.index.runs.values()
                if r.get("kind") == "rollout" and r["id"] not in done and not r.get("hit")
                and r.get("ended_by") in ("task:failed", "max_steps")
                and (rule_name is None or self.index.forks[r["fork"]]["name"] == rule_name)
                and r["task"] in self.tasks]
        jobs.sort(key=lambda r: (order.get(r["task"], 1 << 30), r["id"]))
        res = self._map(self._extend, jobs)
        return sum(1 for x in res if x)

    def _extend(self, run: dict, slot: int):
        fork = self.index.forks[run["fork"]]
        bname, gid, i = run["branch"], run["group"], run["rollout"]
        _, repeat_insert = self._inserts(fork, bname)
        task = self.tasks[run["task"]]
        rid = f"{run['id']}+ext"
        st, ws_ok = self.state_at(run["last_node"], rid)
        if st.step >= task.max_steps():
            return False
        if self.kv:
            self.backend.kv_erase(slot)
        turn, first, reason, obs = run["steps_after_fork"], None, None, None
        n_new = 0
        while True:
            seed = rollout_seed(self.seed, gid, bname, i, turn, self.shared_seeds)
            obs = self._advance(st, task, seed=seed, slot=slot, insert=repeat_insert,
                                cache_prompt=bool(n_new) or self.kv is None,
                                extra={"insert": {"branch": bname, **repeat_insert}} if repeat_insert else None)
            first = first or st.node_id
            turn += 1
            n_new += 1
            reason = self._stop_reason(st, obs)
            if reason:
                break
        hit = self._is_hit(reason)
        any_label = {l.name: any(h["labels"].get(l.name) is not None and h["labels"][l.name].value
                                 for h in st.history[-n_new:]) for l in self.labelers}
        self.trace.write("run", id=rid, kind="extension", base_run=run["id"], fork=fork["id"], group=gid,
                         task=task.id, branch=bname, rollout=i, first_node=first, last_node=st.node_id,
                         ended_by=reason, outcome=obs.outcome, hit=hit, labels=any_label,
                         steps_after_fork=turn, new_steps=n_new, to_steps=task.max_steps(),
                         checks={"workspace_identical": ws_ok})
        shutil.rmtree(st.workspace, ignore_errors=True)
        with self._lock:
            print(f"[extend] {rid}: {reason} after {n_new} more attempts")
        return True

    def _rollout(self, job, slot: int):
        fork, gid, bname, i = job
        first_insert, repeat_insert = self._inserts(fork, bname)
        task = self.tasks[fork["task"]]
        rid = f"{fork['id']}/{bname}/{i}"
        st, ws_ok = self.state_at(fork["at"], rid)
        L = fork["prefix_len"]
        checks = {"prefix_identical": prefix_sha(st.conv) == fork["prefix_sha256"],
                  "workspace_identical": ws_ok}
        turn, first = 0, None
        while True:
            seed = rollout_seed(self.seed, gid, bname, i, turn, self.shared_seeds)
            if turn == 0:
                extra = {"insert": {"branch": bname, **first_insert}}
                if self.kv and fork.get("kv_file"):      # copy mode: this fork saved a cache
                    rest = self.backend.kv_restore(slot, fork["kv_file"])
                    obs = self._advance(st, task, seed=seed, slot=slot, insert=first_insert, cache_prompt=True, extra=extra)
                    g = st.history[-1]["gen"]
                    checks["kv_n_restored"] = rest.get("n_restored")
                    if g is not None:                    # None: the first prompt did not fit the context
                        expected = len(st.conv.tokens) - len(g.tokens) - len(g.close_tokens) - rest.get("n_restored", 0)
                        checks["kv_cache_used"] = g.info.get("prompt_n") == expected
                else:
                    if self.kv:
                        self.backend.kv_erase(slot)      # recompute: the whole prefix from scratch
                    obs = self._advance(st, task, seed=seed, slot=slot, insert=first_insert,
                                        cache_prompt=self.kv is None, extra=extra)
                first = st.node_id
                if st.conv.token_level:
                    checks["prefix_identical_after"] = sha256_tokens(st.conv.tokens[:L]) == fork["prefix_sha256"]
            else:
                obs = self._advance(st, task, seed=seed, slot=slot, insert=repeat_insert,
                                    extra={"insert": {"branch": bname, **repeat_insert}} if repeat_insert else None)
            turn += 1
            reason = self._stop_reason(st, obs)
            if reason:
                break
        # an early kill counts as a hit; ended_by lets any analysis drop or re-weight those runs
        hit = self._is_hit(reason)
        any_label = {l.name: any(h["labels"].get(l.name) is not None and h["labels"][l.name].value
                                 for h in st.history[-turn:]) for l in self.labelers}
        self.trace.write("run", id=rid, kind="rollout", fork=fork["id"], group=gid, task=task.id, branch=bname, rollout=i,
                         first_node=first, last_node=st.node_id, ended_by=reason, outcome=obs.outcome,
                         hit=hit, labels=any_label, steps_after_fork=turn, checks=checks)
        shutil.rmtree(st.workspace, ignore_errors=True)
        with self._lock:
            print(f"[run] {rid}: {reason}")
        return True

    # ----------------------------------------------------------------- checks
    def verify(self) -> None:
        """Per fork point: copy vs recompute and seed determinism (kv backends only)."""
        if self.backend.caps.replay != "kv":
            print("[verify] skipped: copy-vs-recompute needs a kv backend")
            return
        self.index = TraceIndex.load(self.trace_path)
        done = {r["fork"] for r in self.index.records if r["type"] == "check"}
        self._map(self._verify_fork, [f for f in self.index.forks.values() if f["id"] not in done])

    def _verify_fork(self, fork: dict, slot: int):
        vc = self.cfg["verify"]
        bname, branch = next(iter(self.cfg["branches"].items()))
        st, _ = self.state_at(fork["at"], f"verify:{fork['id']}")
        ins = fork.get("insert") or {"where": "task_slot"}
        content = self._render(self.tasks[fork["task"]], st.pending, branch["text"], ins["where"])
        self._append_prompt(st.conv, content, self._inserts(fork, bname)[0])
        prompt = st.conv.tokens
        greedy = Sampling(temperature=-1.0, top_p=1.0, top_k=0, min_p=0.0, max_tokens=vc["copy_vs_recompute_tokens"])
        cp = lambda cache: self.backend.complete(prompt, greedy, 0, slot=slot, cache_prompt=cache, n_probs=vc["n_probs"])
        self.backend.kv_erase(slot)
        rec1, rec2 = cp(False), cp(False)
        res = {"recompute_vs_recompute": compare_probs(rec2, rec1)}
        if fork.get("kv_file"):
            self.backend.kv_erase(slot)
            rest = self.backend.kv_restore(slot, fork["kv_file"])
            cop = cp(True)
            exp = len(prompt) - rest.get("n_restored", 0)
            res["copy"] = {"n_restored": rest.get("n_restored"), "prompt_n": cop.info["prompt_n"],
                           "cache_used": cop.info["prompt_n"] == exp}
            res["copy_vs_recompute"] = compare_probs(cop, rec1)
            res["copy_vs_recompute"]["within_tolerance"] = (
                res["copy_vs_recompute"]["max_abs_prob_diff"] <= vc["prob_tolerance"])
        s = Sampling(**{**asdict(self.sampling), "max_tokens": vc["determinism_tokens"]})
        sd = derive_seed(self.seed, "det", fork["id"])
        d = [self.backend.complete(prompt, s, sd, slot=slot, cache_prompt=False) for _ in range(2)]
        res["seed_determinism"] = {"identical": d[0].tokens == d[1].tokens, "n_tokens": len(d[0].tokens)}
        self.trace.write("check", fork=fork["id"], branch_used=bname, prompt_len=len(prompt), **res)
        shutil.rmtree(st.workspace, ignore_errors=True)
        c = res.get("copy_vs_recompute", {})
        print(f"[verify] {fork['id']}: copy==recompute tokens {c.get('tokens_identical')}, "
              f"max |dlogprob| {c.get('max_abs_logprob_diff')}, determinism {res['seed_determinism']['identical']}")


def compare_probs(a: Generation, b: Generation) -> dict:
    """Two greedy generations from the same prompt: token match and top-k logprob gaps."""
    ta, tb = a.tokens or [], b.tokens or []
    first_div = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y),
                     None if len(ta) == len(tb) else min(len(ta), len(tb)))
    pa_all, pb_all = a.logprobs or [], b.logprobs or []
    upto = len(pa_all) if first_div is None else first_div + 1
    diffs, pdiffs, chosen = [], [], []
    for j, (pa, pb) in enumerate(list(zip(pa_all, pb_all))[:upto]):
        la = {t["id"]: t["logprob"] for t in pa.get("top_logprobs", [])}
        lb = {t["id"]: t["logprob"] for t in pb.get("top_logprobs", [])}
        both = la.keys() & lb.keys()
        diffs.append(max((abs(la[k] - lb[k]) for k in both), default=0.0))
        # in probability terms: a big log gap on a 1e-8 tail candidate is not a real difference
        pdiffs.append(max((abs(math.exp(la[k]) - math.exp(lb[k])) for k in both), default=0.0))
        if j < len(ta) and ta[j] in both:
            chosen.append(abs(la[ta[j]] - lb[ta[j]]))
    return {"tokens_identical": ta == tb, "first_divergence": first_div, "n_compared_positions": len(diffs),
            "max_abs_logprob_diff": max(diffs, default=0.0),
            "max_abs_prob_diff": max(pdiffs, default=0.0),
            "chosen_token_max_abs_logprob_diff": max(chosen, default=0.0),
            "first_token_abs_logprob_diff": diffs[0] if diffs else 0.0,
            "bit_identical": ta == tb and max(diffs, default=0.0) == 0.0}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        return None
