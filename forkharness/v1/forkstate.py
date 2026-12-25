"""Saving and restoring a fork point: tokens, run history, workspace files, KV cache."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from .agent import Attempt, RunState
from .chat import Conversation
from .tasks import Task


def sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def manifest(folder: Path) -> dict[str, str]:
    """sha256 of every file under folder, keyed by relative path (posix)."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            out[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def save_fork(st: RunState, fork_dir: Path, kv_file: str | None, extra: dict) -> dict:
    fork_dir.mkdir(parents=True, exist_ok=True)
    ws = fork_dir / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(st.workspace, ws)
    state = {
        "task": asdict(st.task),
        "conversation": st.conv.to_dict(),
        "prefix_len": len(st.conv.tokens),
        "prefix_sha256": sha256_tokens(st.conv.tokens),
        "attempts": [asdict(a) for a in st.attempts],
        "workspace_manifest": manifest(ws),
        "kv_file": kv_file,
        **extra,
    }
    (fork_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return state


def load_fork(fork_dir: Path) -> dict:
    return json.loads((fork_dir / "state.json").read_text(encoding="utf-8"))


def restore_fork(state: dict, fork_dir: Path, branch_ws: Path) -> tuple[RunState, bool]:
    """Rebuild the run at the fork point in a fresh workspace.
    Returns the run state and whether the restored workspace matches the saved manifest."""
    if branch_ws.exists():
        shutil.rmtree(branch_ws)
    shutil.copytree(fork_dir / "workspace", branch_ws)
    ws_ok = manifest(branch_ws) == state["workspace_manifest"]
    conv = Conversation.from_dict(state["conversation"])
    st = RunState(Task(**state["task"]), conv, branch_ws,
                  attempts=[Attempt(**a) for a in state["attempts"]],
                  max_attempts=state.get("max_attempts"))
    return st, ws_ok
