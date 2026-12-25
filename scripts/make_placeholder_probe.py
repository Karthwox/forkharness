"""Write a random unit-vector 'probe' (.npz) to check the probe plumbing before a real probe exists.
Its scores mean nothing.   python scripts/make_placeholder_probe.py OUT.npz --dim 2048 --layer 24"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--dim", type=int, required=True, help="model hidden size (Qwen3-Coder-30B-A3B: 2048)")
ap.add_argument("--layer", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
w = np.random.default_rng(a.seed).standard_normal(a.dim)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, w=w / np.linalg.norm(w), b=0.0, layer=a.layer)
print(f"wrote {a.out}: random direction, dim {a.dim}, layer {a.layer}")
