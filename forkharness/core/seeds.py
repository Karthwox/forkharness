"""Seeds are derived, never drawn: seed = hash(experiment seed, key parts)."""
from __future__ import annotations

import hashlib


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def trunk_seed(exp_seed: int, task_id: str, attempt: int, turn: int) -> int:
    # Same key as the v1 pilot, so trunks (and fork points) reproduce v1 token for token.
    return derive_seed(exp_seed, "trunk", task_id, attempt, turn)


def rollout_seed(exp_seed: int, fork_id: str, branch: str, rollout: int, turn: int, shared: bool) -> int:
    """shared=True gives rollout i of every branch the same seeds (common random numbers)."""
    return derive_seed(exp_seed, "branch", fork_id, "*" if shared else branch, rollout, turn)
