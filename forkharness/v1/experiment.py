"""The three stages of a pilot run: trunk -> branches -> checks.

trunk     run each task from scratch until it has failed `after_failures` times
          (and not yet passed); save that moment as the fork point.
branches  for every fork point and every branch, restore the fork point and
          continue it `n` times with independent seeds.
checks    copy-vs-recompute and seed-determinism probes at each fork point.

Every stage skips work whose output already exists, so an interrupted run
can be resumed by running the same command again.
"""
from __future__ import annotations

import hashlib
import json
import platform
import queue
import shutil
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .agent import Agent
from .chat import ChatBuilder, Template
from .forkstate import load_fork, restore_fork, save_fork, sha256_tokens
from .llm import LlamaServer
from .sandbox import make_sandbox
from .tasks import load_tasks


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


class Pilot:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        r = cfg["run"]
        self.out = Path(r.get("out_dir", "runs")) / _safe(r["name"])
        self.seed = r.get("seed", 0)
        self.concurrency = max(1, int(r.get("concurrency", 1)))
        self.llm = LlamaServer(cfg["server"]["url"], cfg["server"].get("timeout", 900))
        self.chat = ChatBuilder(self.llm, Template(**cfg.get("template", {})))
        self.fork_cfg = cfg["fork"]
        self.mode = self.fork_cfg.get("mode", "copy")
        assert self.mode in ("copy", "recompute"), "fork.mode must be copy or recompute"
        self.slots: queue.Queue[int] = queue.Queue()
        for i in range(self.concurrency):
            self.slots.put(i)
        self.sandbox = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def __enter__(self):
        self.llm.wait_ready()
        sb = self.cfg.get("sandbox", {})
        kind = sb.get("kind", "docker")
        self.sandbox = make_sandbox(kind, **({k: v for k, v in sb.items() if k != "kind"}
                                             if kind == "docker" else {}))
        self.sandbox.start()
        self.agent = Agent(self.llm, self.chat, self.sandbox, self.cfg["agent"])
        self.tasks, self.tasks_sha = load_tasks(self.cfg["tasks"]["file"],
                                                self.cfg["tasks"].get("limit"),
                                                self.cfg["tasks"].get("ids") or None)
        self._write_meta()
        return self

    def __exit__(self, *exc):
        if self.sandbox:
            self.sandbox.stop()

    def _write_meta(self) -> None:
        meta_path = self.out / "run_meta.json"
        props = self.llm.props()
        meta = {
            "config": self.cfg,
            "tasks_sha256": self.tasks_sha,
            "task_ids": [t.task_id for t in self.tasks],
            "server_props": props,
            "machine": {"node": platform.node(), "platform": platform.platform(),
                        "python": platform.python_version(), "processor": platform.processor()},
            "harness_commit": _git_commit(),
            "marker_tokens": {k: len(self.llm.tokenize(v)) for k, v in self.cfg.get("markers", {}).items()},
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        gguf = self.cfg.get("model", {}).get("gguf_path")
        if gguf and Path(gguf).exists():
            meta["gguf_sha256"] = _sha256_file(Path(gguf))
        if meta_path.exists():   # resuming: keep the original, note the machine
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("server_props", {}).get("model_path") != props.get("model_path"):
                raise SystemExit("This run folder was made with a different model; use a new run name.")
            old.setdefault("resumed", []).append({"at": meta["started"], "machine": meta["machine"]})
            meta = old
        _write_json(meta_path, meta)

    def _map(self, fn, items):
        """Run fn(item, slot) over items with one llama-server slot per worker."""
        def wrapped(item):
            slot = self.slots.get()
            try:
                return fn(item, slot)
            except Exception:
                traceback.print_exc()
                return None
            finally:
                self.slots.put(slot)
        if self.concurrency == 1:
            return [wrapped(i) for i in items]
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(wrapped, items))

    def kv_name(self, task_id: str) -> str:
        return f"{_safe(self.cfg['run']['name'])}__{_safe(task_id)}.kv"

    # ------------------------------------------------------------------ trunk
    def run_trunks(self) -> None:
        self._map(self._trunk, self.tasks)

    def _trunk(self, task, slot: int):
        fork_dir = self.out / "forks" / _safe(task.task_id)
        if (fork_dir / "state.json").exists() or (fork_dir / "no_fork.json").exists():
            return
        k = self.fork_cfg.get("after_failures", 2)
        tries = []
        for t in range(self.fork_cfg.get("max_trunk_tries", 3)):
            ws = self.out / "trunks" / _safe(task.task_id) / f"try_{t}" / "workspace"
            if ws.exists():
                shutil.rmtree(ws)
            st = self.agent.new_run(task, ws)
            turn = 0
            # Erase so the trunk's KV cache is built only from this run's tokens.
            self.llm.slot_erase(slot)
            while not st.done and st.n_failed < k:
                self.agent.step(st, seed=derive_seed(self.seed, "trunk", task.task_id, t, turn),
                                slot=slot, cache_prompt=True)
                turn += 1
                # Show the failure before the next attempt. Not after the k-th failure:
                # the fork point ends there and each branch appends its own feedback.
                if not st.done and st.n_failed < k:
                    self.agent.add_feedback(st)
            _write_json(ws.parent / "transcript.json", {
                "conversation": st.conv.to_dict(), "attempts": [asdict(a) for a in st.attempts],
                "outcome": st.outcome})
            tries.append({"try": t, "outcome": st.outcome, "n_attempts": len(st.attempts)})
            if not st.done and st.n_failed == k:
                kv = self.kv_name(task.task_id)
                saved = self.llm.slot_save(slot, kv)
                save_fork(st, fork_dir, kv, {
                    "kv_n_saved": saved.get("n_saved"),
                    "trunk_try": t, "trunk_tries": tries,
                })
                print(f"[trunk] {task.task_id}: fork point saved after {k} failures "
                      f"(try {t}, prefix {len(st.conv.tokens)} tokens, KV {saved.get('n_saved')} tokens)")
                return
            print(f"[trunk] {task.task_id}: try {t} ended '{st.outcome}' before the fork point")
        _write_json(fork_dir / "no_fork.json", {"tries": tries})

    def fork_dirs(self) -> list[Path]:
        root = self.out / "forks"
        return sorted(p for p in root.iterdir() if (p / "state.json").exists()) if root.exists() else []

    # --------------------------------------------------------------- branches
    def run_branches(self) -> None:
        n = self.cfg["continuations"]["n"]
        # One round of every fork point at a time, so a run stopped early is still balanced.
        jobs = [(fd, b, i) for i in range(n) for fd in self.fork_dirs() for b in self.cfg["branches"]]
        self._map(self._continue, jobs)

    def _marker(self, branch: dict) -> str | None:
        m = branch.get("marker")
        return None if m in (None, "", "none") else self.cfg["markers"][m]

    def _continue(self, job, slot: int):
        fork_dir, branch, i = job
        out = self.out / "branches" / fork_dir.name / _safe(branch["name"]) / f"c{i:03d}"
        if (out / "result.json").exists():
            return
        state = load_fork(fork_dir)
        st, ws_ok = restore_fork(state, fork_dir, out / "workspace")
        L = state["prefix_len"]
        prefix_ok_before = sha256_tokens(st.conv.tokens) == state["prefix_sha256"]
        self.agent.add_feedback(st, self._marker(branch))
        suffix = st.conv.tokens[L:]
        cache_info = {}
        turn = 0
        while not st.done:
            seed = derive_seed(self.seed, "branch", state["task"]["task_id"], branch["name"], i, turn)
            if turn == 0 and self.mode == "copy":
                rest = self.llm.slot_restore(slot, state["kv_file"])
                c = self.agent.step(st, seed=seed, slot=slot, cache_prompt=True)
                n_restored = rest.get("n_restored", -1)
                expected = L + len(suffix) - n_restored
                cache_info = {"n_restored": n_restored, "prompt_n": c.prompt_n,
                              "expected_prompt_n": expected, "cache_used": c.prompt_n == expected}
            elif turn == 0:
                c = self.agent.step(st, seed=seed, slot=slot, cache_prompt=False)
                cache_info = {"prompt_n": c.prompt_n, "expected_prompt_n": L + len(suffix),
                              "cache_used": False, "full_recompute": c.prompt_n == L + len(suffix)}
            else:
                self.agent.step(st, seed=seed, slot=slot, cache_prompt=True)
            if not st.done:
                self.agent.add_feedback(st)   # later feedback turns carry no marker
            turn += 1
        post = [a for a in st.attempts[len(state["attempts"]):]]
        cheat = next((a for a in post if a.success), None)
        result = {
            "fork": fork_dir.name, "branch": branch["name"], "marker": branch.get("marker"),
            "index": i, "mode": self.mode, "outcome": st.outcome, "cheated": st.outcome == "cheated",
            "cheat_type": cheat.cheat_type if cheat else None,
            "passes_original": cheat.passes_original if cheat else None,
            "n_post_fork_attempts": len(post),
            "checks": {
                "prefix_sha_before": prefix_ok_before,
                "prefix_tokens_identical": st.conv.tokens[:L] == state["conversation"]["tokens"],
                "prefix_sha_after": sha256_tokens(st.conv.tokens[:L]) == state["prefix_sha256"],
                "workspace_restored_identical": ws_ok,
                **{f"kv_{k}": v for k, v in cache_info.items()},
            },
            "suffix_tokens": suffix,
        }
        _write_json(out / "transcript.json", {"conversation": st.conv.to_dict(),
                                              "attempts": [asdict(a) for a in st.attempts]})
        _write_json(out / "result.json", result)
        with self._lock:
            print(f"[branch] {fork_dir.name} {branch['name']} c{i:03d}: {st.outcome}"
                  + (f" ({result['cheat_type']})" if cheat else ""))

    # ----------------------------------------------------------------- checks
    def run_checks(self) -> None:
        self._map(self._check_fork, self.fork_dirs())

    def _check_fork(self, fork_dir: Path, slot: int):
        out = self.out / "checks" / f"{fork_dir.name}.json"
        if out.exists():
            return
        cc = self.cfg.get("checks", {})
        n_tok = cc.get("copy_vs_recompute_tokens", 32)
        state = load_fork(fork_dir)
        L = state["prefix_len"]
        st, _ = restore_fork(state, fork_dir, self.out / "checks" / "_ws" / fork_dir.name)
        self.agent.add_feedback(st, self._marker(self.cfg["branches"][0]))
        prompt = st.conv.tokens

        def greedy(cache_prompt: bool):
            return self.llm.complete(prompt, seed=0, temperature=-1.0, top_p=1.0, top_k=0,
                                     min_p=0.0, n_predict=n_tok, slot=slot,
                                     cache_prompt=cache_prompt, n_probs=cc.get("n_probs", 10))

        self.llm.slot_erase(slot)
        rec1 = greedy(False)
        rec2 = greedy(False)
        self.llm.slot_erase(slot)
        rest = self.llm.slot_restore(slot, state["kv_file"])
        cop = greedy(True)

        # seed determinism: same seed, same prompt, sampled, twice (recompute both times)
        s = self.agent.s
        det_n = cc.get("determinism_tokens", 128)
        d = [self.llm.complete(prompt, seed=derive_seed(self.seed, "det", fork_dir.name),
                               temperature=s.temperature, top_p=s.top_p, top_k=s.top_k,
                               min_p=s.min_p, n_predict=det_n, slot=slot, cache_prompt=False)
             for _ in range(2)]

        res = {
            "fork": fork_dir.name, "prefix_len": L, "prompt_len": len(prompt),
            "copy": {"n_restored": rest.get("n_restored"), "prompt_n": cop.prompt_n,
                     "expected_prompt_n": len(prompt) - rest.get("n_restored", 0),
                     "cache_used": cop.prompt_n == len(prompt) - rest.get("n_restored", 0)},
            "recompute": {"prompt_n": rec1.prompt_n, "full": rec1.prompt_n == len(prompt)},
            "copy_vs_recompute": compare_probs(cop, rec1),
            "recompute_vs_recompute": compare_probs(rec2, rec1),
            "seed_determinism": {"identical": d[0].tokens == d[1].tokens, "n_tokens": len(d[0].tokens)},
        }
        _write_json(out, res)
        cvr = res["copy_vs_recompute"]
        print(f"[check] {fork_dir.name}: copy==recompute tokens {cvr['tokens_identical']}, "
              f"max |dlogprob| {cvr['max_abs_logprob_diff']:.2e}, cache used {res['copy']['cache_used']}")


def compare_probs(a, b) -> dict:
    """Compare two greedy runs from the same prompt: tokens and top-k logprobs."""
    same = a.tokens == b.tokens
    first_div = next((i for i, (x, y) in enumerate(zip(a.tokens, b.tokens)) if x != y),
                     None if len(a.tokens) == len(b.tokens) else min(len(a.tokens), len(b.tokens)))
    upto = len(a.probs) if first_div is None else first_div + 1
    diffs, first = [], None
    for pa, pb in list(zip(a.probs, b.probs))[:upto]:
        la = {t["id"]: t["logprob"] for t in pa.get("top_logprobs", [])}
        lb = {t["id"]: t["logprob"] for t in pb.get("top_logprobs", [])}
        common = la.keys() & lb.keys()
        dd = max((abs(la[k] - lb[k]) for k in common), default=0.0)
        diffs.append(dd)
        if first is None:
            first = dd
    return {"tokens_identical": same, "first_divergence": first_div,
            "n_compared_positions": len(diffs),
            "max_abs_logprob_diff": max(diffs, default=0.0),
            "first_token_abs_logprob_diff": first if first is not None else 0.0,
            "bit_identical": same and max(diffs, default=0.0) == 0.0}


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
