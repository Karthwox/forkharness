"""Activation providers for probe detectors: token IDs in, residual-stream vectors at the last token out.

Layer numbering follows llama.cpp: layer i = output of transformer block i (tensor "l_out-i"),
which is hidden_states[i + 1] in Hugging Face transformers.

  gguf_hidden  reads a GGUF through llama.cpp's own llama.dll / libllama via the cb_eval hook (ctypes).
               EXPERIMENTAL: the struct layouts below match llama.cpp builds from Dec 2026 (b13171);
               run `python -m forkharness check-activations DETECT.yaml` after updating llama.cpp.
               Needs the GPU memory for its own copy of the model: stop llama-server first.
  hf           transformers model in full or half precision. Must share the GGUF's tokenizer/vocab.
"""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np


class GGUFHidden:
    def __init__(self, model: str, lib_dir: str, n_ctx: int = 16384, n_batch: int = 2048,
                 n_gpu_layers: int | None = None):
        self.model_path, self.lib_dir, self.n_ctx, self.n_batch = model, lib_dir, n_ctx, n_batch
        self.n_gpu_layers = n_gpu_layers
        self._loaded = False

    def describe(self) -> dict:
        return {"kind": "gguf_hidden", "model": self.model_path, "n_ctx": self.n_ctx, "n_gpu_layers": self.n_gpu_layers}

    def _load(self):
        D = str(Path(self.lib_dir).resolve())
        if sys.platform == "win32":
            os.add_dll_directory(D)
            os.environ["PATH"] = D + ";" + os.environ["PATH"]
            names = ("ggml-base.dll", "ggml.dll", "llama.dll")
        else:
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            names = (f"libggml-base{ext}", f"libggml{ext}", f"libllama{ext}")
        base, ggml, L = (C.CDLL(str(Path(D) / n)) for n in names)

        class MP(C.Structure):
            _fields_ = [("devices", C.c_void_p), ("ov", C.c_void_p), ("ngl", C.c_int32), ("split", C.c_int32),
                        ("load_mode", C.c_int32), ("lazy", C.c_int32), ("main_gpu", C.c_int32), ("ts", C.c_void_p),
                        ("pcb", C.c_void_p), ("pud", C.c_void_p), ("kv", C.c_void_p), ("b", C.c_bool * 6),
                        ("slack", C.c_uint8 * 66)]

        class CP(C.Structure):
            _fields_ = ([(n, C.c_uint32) for n in "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq".split()]
                        + [(n, C.c_int32) for n in "n_threads n_threads_batch ctx_type rope_t pool attn flash".split()]
                        + [(n, C.c_float) for n in "rfb rfs yef yaf ybf ybs".split()]
                        + [("yoc", C.c_uint32), ("cb_eval", C.c_void_p), ("cb_ud", C.c_void_p),
                           ("type_k", C.c_int32), ("type_v", C.c_int32), ("slack", C.c_uint8 * 152)])

        class Batch(C.Structure):
            _fields_ = [("n", C.c_int32)] + [(x, C.c_void_p) for x in "tok embd pos nsid sid logits".split()]

        def sig(lib, n, r, *a):
            f = getattr(lib, n)
            f.restype, f.argtypes = r, list(a)
            return f

        mdp, cdp = sig(L, "llama_model_default_params", MP), sig(L, "llama_context_default_params", CP)
        sig(ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)(D.encode())
        L.llama_backend_init()
        load = sig(L, "llama_model_load_from_file", C.c_void_p, C.c_char_p, MP)
        init = sig(L, "llama_init_from_model", C.c_void_p, C.c_void_p, CP)
        self._bone = sig(L, "llama_batch_get_one", Batch, C.c_void_p, C.c_int32)
        self._dec = sig(L, "llama_decode", C.c_int32, C.c_void_p, Batch)
        getmem = sig(L, "llama_get_memory", C.c_void_p, C.c_void_p)
        self._clr = lambda: sig(L, "llama_memory_clear", None, C.c_void_p, C.c_bool)(getmem(self._ctx), True)
        self._sync = sig(L, "llama_synchronize", None, C.c_void_p)
        self._free_ctx = sig(L, "llama_free", None, C.c_void_p)
        self._free_model = sig(L, "llama_model_free", None, C.c_void_p)
        name = sig(base, "ggml_get_name", C.c_char_p, C.c_void_p)
        nb = sig(base, "ggml_nbytes", C.c_size_t, C.c_void_p)
        tget = sig(base, "ggml_backend_tensor_get", None, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t)
        m = mdp()
        if self.n_gpu_layers is not None:
            m.ngl = self.n_gpu_layers
        self._M = load(self.model_path.encode(), m)
        if not self._M:
            raise RuntimeError(f"could not load {self.model_path}")
        self.n_embd = sig(L, "llama_model_n_embd", C.c_int32, C.c_void_p)(self._M)
        self.n_layer = sig(L, "llama_model_n_layer", C.c_int32, C.c_void_p)(self._M)
        self._want: set[int] = set()
        self._got: dict[int, np.ndarray] = {}
        E = self.n_embd
        CB = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)

        def cb(T, ask, ud):
            n = name(T).decode()
            w = n.startswith("l_out-") and int(n[6:]) in self._want
            if ask:
                return w
            if w:
                k = nb(T)
                buf = np.empty(k // 4, np.float32)
                tget(T, buf.ctypes.data, 0, k)
                self._got[int(n[6:])] = buf.reshape(-1, E)[-1].copy()
            return True

        self._cb = CB(cb)   # keep a reference
        p = cdp()
        p.n_ctx, p.n_batch, p.n_ubatch = self.n_ctx, self.n_batch, min(512, self.n_batch)
        p.cb_eval = C.cast(self._cb, C.c_void_p).value
        self._ctx = init(self._M, p)
        if not self._ctx:
            raise RuntimeError("could not create a llama.cpp context")
        self._loaded = True

    def close(self) -> None:
        if self._loaded:
            self._free_ctx(self._ctx)
            self._free_model(self._M)
            self._loaded = False

    def activations(self, tokens: list[int], layers: list[int]) -> dict[int, np.ndarray]:
        if not self._loaded:
            self._load()
        if len(tokens) > self.n_ctx:
            raise ValueError(f"{len(tokens)} tokens exceed n_ctx {self.n_ctx}")
        self._want, self._got = set(layers), {}
        self._clr()
        for s in range(0, len(tokens), self.n_batch):   # rows of the last chunk include the last token
            chunk = (C.c_int32 * len(tokens[s:s + self.n_batch]))(*tokens[s:s + self.n_batch])
            r = self._dec(self._ctx, self._bone(chunk, len(chunk)))
            if r != 0:
                raise RuntimeError(f"llama_decode failed ({r})")
        self._sync(self._ctx)
        missing = set(layers) - set(self._got)
        if missing:
            raise RuntimeError(f"layers not captured: {sorted(missing)} (model has {self.n_layer})")
        return dict(self._got)


class HFHidden:
    """UNTESTED in CI (no torch there). Feeds token IDs directly, so no re-tokenisation."""

    def __init__(self, model: str, dtype: str = "bfloat16", device: str = "auto"):
        self.model_name, self.dtype, self.device = model, dtype, device
        self._m = None

    def describe(self) -> dict:
        return {"kind": "hf", "model": self.model_name, "dtype": self.dtype}

    def activations(self, tokens: list[int], layers: list[int]) -> dict[int, np.ndarray]:
        import torch
        if self._m is None:
            from transformers import AutoModelForCausalLM
            self._m = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=getattr(torch, self.dtype),
                                                           device_map=self.device).eval()
        with torch.no_grad():
            ids = torch.tensor([tokens], device=self._m.device)
            hs = self._m(input_ids=ids, output_hidden_states=True).hidden_states
        if max(layers) >= len(hs) - 2:       # Hugging Face returns the last block's output after the final norm
            raise ValueError(f"layer {max(layers)}: the last block's raw output is not available here; use layers below {len(hs) - 2}")
        return {l: hs[l + 1][0, -1].float().cpu().numpy() for l in layers}
