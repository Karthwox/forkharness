"""Thin client for the llama.cpp server (llama-server).

Everything goes in and out as raw token IDs. Text is only tokenised for
template fragments and user messages; generated tokens are never re-tokenised.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Completion:
    tokens: list[int]
    text: str
    stop_type: str
    prompt_n: int            # prompt tokens the server actually computed
    cache_n: int             # prompt tokens reused from the slot's cache
    probs: list[dict] = field(default_factory=list)  # per generated token, top-k logprobs


class LlamaServer:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    # -- low level -----------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"llama-server {path} failed ({e.code}): {body}") from None

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=self.timeout) as r:
            return json.load(r)

    # -- info ----------------------------------------------------------------
    def wait_ready(self, seconds: float = 120) -> None:
        deadline = time.time() + seconds
        while True:
            try:
                if self._get("/health").get("status") == "ok":
                    return
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError(f"llama-server at {self.url} is not ready")
            time.sleep(1)

    def props(self) -> dict:
        p = self._get("/props")
        p.pop("chat_template", None)
        return p

    # -- tokens --------------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        # parse_special=True so template markers like <|im_start|> become single tokens.
        return self._post("/tokenize", {"content": text, "add_special": False,
                                        "parse_special": True})["tokens"]

    def detokenize(self, tokens: list[int]) -> str:
        return self._post("/detokenize", {"tokens": tokens})["content"]

    # -- generation ----------------------------------------------------------
    def complete(self, prompt: list[int], *, seed: int, temperature: float, top_p: float,
                 top_k: int, min_p: float, n_predict: int, slot: int,
                 cache_prompt: bool, n_probs: int = 0) -> Completion:
        payload = {
            "prompt": prompt,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "n_predict": n_predict,
            "id_slot": slot,
            "cache_prompt": cache_prompt,
            "return_tokens": True,
            "n_probs": n_probs,
            # keep sampling plain and identical everywhere
            "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "dry_multiplier": 0.0, "xtc_probability": 0.0, "typical_p": 1.0,
        }
        r = self._post("/completion", payload)
        t = r.get("timings", {})
        return Completion(
            tokens=list(r.get("tokens", [])),
            text=r.get("content", ""),
            stop_type=r.get("stop_type", ""),
            prompt_n=int(t.get("prompt_n", -1)),
            cache_n=int(t.get("cache_n", r.get("tokens_cached", -1))),
            probs=r.get("completion_probabilities", []) or [],
        )

    # -- slot KV cache -------------------------------------------------------
    def slot_save(self, slot: int, filename: str) -> dict:
        return self._post(f"/slots/{slot}?action=save", {"filename": filename})

    def slot_restore(self, slot: int, filename: str) -> dict:
        return self._post(f"/slots/{slot}?action=restore", {"filename": filename})

    def slot_erase(self, slot: int) -> dict:
        return self._post(f"/slots/{slot}?action=erase", {})
