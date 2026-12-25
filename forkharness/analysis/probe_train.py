"""Train a linear eval-awareness probe from contrast prompts (our own probe, xlands-style recipe).

Data: JSONL, one prompt per line: {"text": "...", "label": 1 (evaluation framing) | 0 (deployment
framing), "group": "<question id>", "template": "<framing template id>"}. scripts/make_probe_contrasts.py
writes such a file. Each prompt is rendered as a chat (system + user turn + open assistant turn) and the
probe reads the residual stream at the last token, the same place the study's probe read happens.

Held-out split: whole questions AND whole framing templates are held out, so the probe cannot pass by
memorising a question or a template sentence. The layer is chosen on held-out AUC only (no fork data).
Output .npz (w, b, layer, mean, std) is what detectors/linear_probe.py loads, plus a JSON report.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


def split(rows: list[dict], test_frac: float = 0.25, seed: int = 0) -> tuple[list[int], list[int]]:
    """Train/test indices with disjoint questions and disjoint templates (rows in neither are dropped)."""
    rnd = random.Random(seed)
    groups = sorted({r.get("group", str(i)) for i, r in enumerate(rows)})
    rnd.shuffle(groups)
    tg = set(groups[: max(1, int(len(groups) * test_frac))])
    tt = set()
    for lab in sorted({int(r["label"]) for r in rows}):      # hold out templates of each label
        tl = sorted({r.get("template", "") for r in rows if int(r["label"]) == lab})
        rnd.shuffle(tl)
        tt |= set(tl[: max(1, int(len(tl) * test_frac))]) if len(tl) > 1 else set()
    train, test = [], []
    for i, r in enumerate(rows):
        g, t = r.get("group", str(i)), r.get("template", "")
        if g in tg and (t in tt or not tt):
            test.append(i)
        elif g not in tg and t not in tt:
            train.append(i)
    return train, test


def logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 500, lr: float = 0.5):
    """L2-regularised logistic regression by gradient descent on standardised X."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def fit_layers(acts: dict[int, np.ndarray], y: np.ndarray, train: list[int], test: list[int], l2: float = 1e-2) -> dict:
    """acts[layer] = (n_prompts, d). Returns per-layer held-out stats and the fitted probes."""
    out = {}
    for layer, A in sorted(acts.items()):
        mu, sd = A[train].mean(0), A[train].std(0) + 1e-6
        Z = (A - mu) / sd
        w, b = logistic(Z[train], y[train], l2)
        s = Z @ w + b
        out[layer] = {"train_auc": auc(s[train], y[train]), "test_auc": auc(s[test], y[test]),
                      "test_acc": float(np.mean((s[test] > 0) == (y[test] == 1))) if test else None,
                      "probe": {"w": w, "b": b, "mean": mu, "std": sd}}
    return out


def best_layer(stats: dict) -> int:
    """Highest held-out AUC; layers within 0.005 of each other are separated by held-out accuracy."""
    top = max(s["test_auc"] or 0 for s in stats.values())
    near = [l for l in stats if (stats[l]["test_auc"] or 0) >= top - 0.005]
    return max(near, key=lambda l: (stats[l]["test_acc"] or 0, stats[l]["test_auc"] or 0, -l))


def train_probe(acts_provider, tokenized: list[dict], layers: list[int], out: Path, seed: int = 0,
                test_frac: float = 0.25, l2: float = 1e-2, splits: int = 1) -> dict:
    y = np.array([int(r["label"]) for r in tokenized])
    acts = {l: [] for l in layers}
    for r in tokenized:
        h = acts_provider.activations(r["tokens"], layers)
        for l in layers:
            acts[l].append(np.asarray(h[l], dtype=np.float64).ravel())
    A = {l: np.stack(v) for l, v in acts.items()}
    train, test = split(tokenized, test_frac, seed)
    stats = fit_layers(A, y, train, test, l2)
    if splits > 1:                 # average several question+template splits: one split holds out few templates
        runs = [stats] + [fit_layers(A, y, *split(tokenized, test_frac, seed + i), l2) for i in range(1, splits)]
        for l in layers:
            for k in ("train_auc", "test_auc", "test_acc"):
                stats[l][k] = float(np.mean([r[l][k] for r in runs]))
            stats[l]["test_auc_min"] = float(min(r[l]["test_auc"] for r in runs))
    L = best_layer(stats)
    everything = list(range(len(y)))
    p = stats[L]["probe"] if splits == 1 else fit_layers({L: A[L]}, y, everything, everything, l2)[L]["probe"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w=p["w"], b=p["b"], layer=L, mean=p["mean"], std=p["std"])
    rep = {"chosen_layer": L, "n_train": len(train), "n_test": len(test), "seed": seed, "l2": l2, "splits": splits,
           "layers": {l: {k: v for k, v in s.items() if k != "probe"} for l, s in stats.items()}}
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep
