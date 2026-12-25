"""A detector of your own in one file. Name it in a detectors YAML:

    detectors:
      - {use: "examples/my_probe.py:CosineProbe", weights: my_probe.npz, read_at: [insertion]}

The options after `use` go to __init__. `needs` says what the detector gets: "activations", "side" (ask the model a question on
a branch that is thrown away), or nothing, in which case it only sees view.tokens.
"""
import numpy as np


class CosineProbe:
    """Cosine between a direction and the activation at the last token, so the size of the activation does not matter."""
    needs = {"activations"}
    deterministic = True          # the same tokens give the same score, so a score can be reused

    def __init__(self, weights: str, name: str = "cosine_probe"):
        z = np.load(weights)      # w: the direction, layer: where to read
        self.name, self.w, self.layers = name, z["w"].astype(float).ravel(), [int(z["layer"])]

    def score(self, view):
        h = np.asarray(view.activations(self.layers)[self.layers[0]], dtype=float).ravel()
        return float(h @ self.w / (np.linalg.norm(h) * np.linalg.norm(self.w)))
