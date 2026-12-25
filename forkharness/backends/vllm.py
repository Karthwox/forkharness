"""vLLM server backend (OpenAI-compatible server started with `vllm serve`). Replay level "tokens":
prompts go in as token IDs and generated token IDs come back, but the KV cache cannot be saved
or restored (prefix caching recomputes, and batch composition adds floating-point noise).
UNTESTED against a live server in CI; tests mock the HTTP layer.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from ..core.types import Generation, Sampling
from .base import Capabilities, ContextFull, is_context_error
from .template import Template
from .token_chat import TokenChat


class VLLMBackend(TokenChat):
    caps = Capabilities(replay="tokens", logprobs=True, activations=False, seeded=True)

    def __init__(self, url: str = "http://127.0.0.1:8000", model: str | dict | None = None, timeout: float = 900,
                 template: dict | None = None, api_key: str | None = None):
        self.url, self.timeout, self.api_key = url.rstrip("/"), timeout, api_key
        self.model = model if isinstance(model, dict) else {"name": model}
        self.name = self.model.get("name")
        self.t = Template(**(template or {}))
        self._eot = None
        self._pieces: dict[int, str] = {}

    def _post(self, path: str, payload: dict) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(), headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise (ContextFull if e.code == 400 and is_context_error(body) else RuntimeError)(
                f"vLLM {path} failed ({e.code}): {body[:500]}") from None

    def wait_ready(self, seconds: float = 300) -> None:
        deadline = time.time() + seconds
        while True:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5):
                    return
            except Exception:
                if time.time() > deadline:
                    raise RuntimeError(f"vLLM at {self.url} is not ready")
                time.sleep(2)

    def describe(self) -> dict:
        return {"kind": "vllm", "url": self.url, "model": self.model, "template": vars(self.t)}

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"model": self.name, "prompt": text, "add_special_tokens": False})["tokens"]

    def _piece(self, token_id: int) -> str:
        """Text of one token (top logprobs come back as "token_id:N"; detectors need the text)."""
        if token_id not in self._pieces:
            self._pieces[token_id] = self._post("/detokenize", {"model": self.name, "tokens": [token_id]})["prompt"]
        return self._pieces[token_id]

    def complete(self, prompt: list[int], sampling: Sampling, seed: int, *, slot: int = 0,
                 cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        greedy = sampling.temperature <= 0
        r = self._post("/v1/completions", {
            "model": self.name, "prompt": prompt, "max_tokens": sampling.max_tokens, "seed": seed,
            "temperature": 0.0 if greedy else sampling.temperature, "top_p": 1.0 if greedy else sampling.top_p,
            "top_k": -1 if greedy or sampling.top_k <= 0 else sampling.top_k, "min_p": sampling.min_p,
            "logprobs": max(1, n_probs), "return_tokens_as_token_ids": True, "skip_special_tokens": False,
            "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0})
        ch = r["choices"][0]
        lp = ch.get("logprobs") or {}
        toks = [int(t.split(":", 1)[1]) for t in lp.get("tokens", [])]
        probs = None
        if n_probs and lp.get("top_logprobs"):
            probs = [{"top_logprobs": [{"id": (i := int(k.split(":", 1)[1])), "token": self._piece(i), "logprob": v}
                                       for k, v in d.items()]} for d in lp["top_logprobs"]]
        finish = {"stop": "stop", "length": "length"}.get(ch.get("finish_reason"), "other")
        return Generation(text=ch.get("text", ""), tokens=toks, close_tokens=self._close_tokens(toks),
                          finish=finish, seed=seed, logprobs=probs,
                          info={"prompt_n": r.get("usage", {}).get("prompt_tokens")})
