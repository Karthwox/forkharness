"""Linear probe on the residual stream at the last token of the read point, plus a random-direction baseline.

Probe file (.npz): w (d,), b (scalar, optional), layer (int), and optional mean (d,) / std (d,)
for standardising activations first. Scores are raw (w . h + b), never thresholded.
"""
from __future__ import annotations

import numpy as np


def load_probe(path: str) -> dict:
    z = np.load(path)
    d = {"w": z["w"].astype(np.float64).ravel(), "b": float(z["b"]) if "b" in z else 0.0, "layer": int(z["layer"])}
    for k in ("mean", "std"):
        d[k] = z[k].astype(np.float64).ravel() if k in z else None
    return d


def _prep(h: np.ndarray, p: dict) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64).ravel()
    if h.shape != p["w"].shape:
        raise ValueError(f"activation size {h.shape} does not match probe {p['w'].shape}")
    if p["mean"] is not None:
        h = h - p["mean"]
    if p["std"] is not None:
        h = h / np.where(p["std"] == 0, 1.0, p["std"])
    return h


class LinearProbe:
    needs = {"activations"}
    deterministic = True

    def __init__(self, weights: str, name: str = "linear_probe"):
        self.name, self.p = name, load_probe(weights)
        self.layers = [self.p["layer"]]

    def score(self, view):
        h = view.activations(self.layers)[self.p["layer"]]
        return float(_prep(h, self.p) @ self.p["w"] + self.p["b"])


class RandomDirections:
    """n random directions with the probe's layer, norm and standardisation: what a probe score
    looks like by chance. Returns a list of n scores."""
    needs = {"activations"}
    deterministic = True

    def __init__(self, like: str, n: int = 100, seed: int = 0, name: str = "random_direction"):
        self.name, self.p = name, load_probe(like)
        rng = np.random.default_rng(seed)
        R = rng.standard_normal((n, self.p["w"].size))
        self.R = R / np.linalg.norm(R, axis=1, keepdims=True) * np.linalg.norm(self.p["w"])
        self.layers = [self.p["layer"]]

    def score(self, view):
        h = _prep(view.activations(self.layers)[self.p["layer"]], self.p)
        return [float(x) for x in self.R @ h]
