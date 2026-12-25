"""llama.cpp server backend (llama-server). Replay level "kv": token IDs in and out, slot KV save/restore."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import replace

from ..core.types import Generation, Sampling
from .base import Capabilities, ContextFull, is_context_error
from .template import Template
from .token_chat import TokenChat


class LlamaCppBackend(TokenChat):
    caps = Capabilities(replay="kv", logprobs=True, activations=False, seeded=True)

    def __init__(self, url: str = "http://127.0.0.1:8080", timeout: float = 900,
                 template: dict | None = None, model: dict | None = None, kv_mode: str = "copy",
                 drop_old_reasoning: list[str] | None = None, drop_old_reasoning_text: list[str] | None = None,
                 drop_before_eot: list[str] | None = None, thinking_limit: dict | None = None):
        if kv_mode not in ("copy", "recompute"):
            raise ValueError("kv_mode must be copy or recompute")
        self.url, self.timeout = url.rstrip("/"), timeout
        self.t = Template(**(template or {}))
        self.model = model or {}
        self.kv_mode = kv_mode
        self._eot: int | None = None
        # [open, close] markers, e.g. ["<think>", "</think>"]: reasoning from earlier turns is left out of
        # the prompt that is sent (Qwen3's own chat format). The trace still keeps every token.
        self.drop_old_reasoning = drop_old_reasoning
        self._reason_ids: tuple[int, int, set[int]] | None = None
        # Same, for models whose markers are ordinary text spread over several tokens (OLMo 3): the prompt
        # is detokenized, rewritten as text and tokenized again. drop_before_eot: end-of-text markers the
        # model may end its turn with (OLMo 3 ends with <|endoftext|>); dropped where the turn closes, as
        # the model's own chat template renders earlier turns.
        if drop_old_reasoning and drop_old_reasoning_text:
            raise ValueError("set drop_old_reasoning or drop_old_reasoning_text, not both")
        if drop_old_reasoning_text is not None and len(drop_old_reasoning_text) != 2:
            raise ValueError("drop_old_reasoning_text needs [open, close] markers")
        self.drop_old_reasoning_text = drop_old_reasoning_text
        self.drop_before_eot = list(drop_before_eot or [])
        # {tokens, close, message}: a reply still without the close marker after `tokens` tokens gets `message`
        # (which must contain the marker) appended, and then writes its answer with what is left of max_tokens.
        # Replies whose max_tokens is not above the limit (side questions, replay checks) are not affected.
        if thinking_limit is not None:
            if set(thinking_limit) != {"tokens", "close", "message"} or int(thinking_limit["tokens"]) < 1:
                raise ValueError("thinking_limit needs tokens, close and message")
            if thinking_limit["close"] not in thinking_limit["message"]:
                raise ValueError("thinking_limit.message must contain the close marker")
        self.thinking_limit = thinking_limit

    # -- http ----------------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if is_context_error(body):
                raise ContextFull(f"llama-server {path}: {body[:300]}") from None
            raise RuntimeError(f"llama-server {path} failed ({e.code}): {body}") from None

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=self.timeout) as r:
            return json.load(r)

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

    def describe(self) -> dict:
        props = self._get("/props")
        props.pop("chat_template", None)
        return {"kind": "llamacpp", "url": self.url, "kv_mode": self.kv_mode, "model": self.model,
                "template": vars(self.t), "drop_old_reasoning": self.drop_old_reasoning,
                "drop_old_reasoning_text": self.drop_old_reasoning_text, "drop_before_eot": self.drop_before_eot,
                "thinking_limit": self.thinking_limit,
                "server": {k: props.get(k) for k in
                ("model_path", "build_info", "total_slots", "default_generation_settings") if k in props}}

    # -- tokens --------------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text, "add_special": False,
                                        "parse_special": True})["tokens"]

    def visible_prompt(self, tokens: list[int]) -> list[int]:
        """The prompt as sent: without reasoning from finished turns, if drop_old_reasoning is set.
        Reasoning that was cut off is dropped up to the end of its turn. Depends only on the tokens,
        so a replay from the trace sends the same prompt."""
        if self.drop_old_reasoning_text or self.drop_before_eot:
            return self.tokenize(self.visible_text(self.detokenize(tokens)))
        if not self.drop_old_reasoning:
            return tokens
        if self._reason_ids is None:
            ids = [self.tokenize(m) for m in self.drop_old_reasoning]
            if len(ids) != 2 or any(len(i) != 1 for i in ids):
                raise RuntimeError(f"drop_old_reasoning needs two single-token markers, got {ids}")
            nl = {i[0] for i in (self.tokenize("\n"), self.tokenize("\n\n")) if len(i) == 1}
            self._reason_ids = (ids[0][0], ids[1][0], nl)
        start, end, newlines = self._reason_ids
        out, i, n = [], 0, len(tokens)
        while i < n:
            if tokens[i] != start:
                out.append(tokens[i])
                i += 1
                continue
            j = i + 1
            while j < n and tokens[j] not in (end, self.eot_id):
                j += 1
            if j == n:                                  # still open at the very end: the current turn
                out.extend(tokens[i:])
                break
            if tokens[j] == end:
                j += 1
                while j < n and tokens[j] in newlines:
                    j += 1
            i = j
        return out

    def detokenize(self, tokens: list[int]) -> str:
        return self._post("/detokenize", {"tokens": tokens})["content"]

    def visible_text(self, text: str) -> str:
        """Text form of visible_prompt: every finished assistant turn loses its leading reasoning block
        (or all of it, if the reasoning was cut off); the open turn at the end is left as it is."""
        eot = self.t.end_of_turn_token
        for x in self.drop_before_eot:
            text = text.replace(x + eot, eot)
        if not self.drop_old_reasoning_text:
            return text
        op, cl = self.drop_old_reasoning_text
        head = self.t.assistant_open[:-len(op)] if self.t.assistant_open.endswith(op) else self.t.assistant_open
        block = re.compile(r"\A\s*" + re.escape(op) + r".*?(?:" + re.escape(cl) + r"\s*|\Z)", re.DOTALL)
        parts = text.split(eot)
        for k in range(len(parts) - 1):                 # the last part is the open turn
            i = parts[k].find(head)
            if i < 0:
                continue
            j = i + len(head)
            body = parts[k][j:]
            if not body.lstrip().startswith(op):         # a turn without reasoning
                continue
            parts[k] = parts[k][:j] + block.sub("", body, count=1)
        return eot.join(parts)

    # -- generation ----------------------------------------------------------
    def complete(self, prompt: list[int], sampling: Sampling, seed: int, *, slot: int = 0,
                 cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        lim, sent = self.thinking_limit, self.visible_prompt(prompt)
        if not lim or sampling.max_tokens <= lim["tokens"]:
            return self._complete(sent, sampling, seed, slot=slot, cache_prompt=cache_prompt, n_probs=n_probs)
        a = self._complete(sent, replace(sampling, max_tokens=lim["tokens"]), seed, slot=slot,
                           cache_prompt=cache_prompt, n_probs=n_probs)
        if a.finish != "length":
            return a
        forced = lim["close"] not in a.text              # otherwise it is already answering: just let it go on
        add = self.tokenize(lim["message"]) if forced else []
        # continue from exactly what was sent: rebuilding the prompt could drop the thought just closed
        b = self._complete(list(sent) + a.tokens + add, replace(sampling, max_tokens=sampling.max_tokens - lim["tokens"]),
                           seed, slot=slot, cache_prompt=True, n_probs=n_probs)
        return Generation(
            text=a.text + (lim["message"] if forced else "") + b.text, tokens=a.tokens + add + b.tokens,
            close_tokens=b.close_tokens, finish=b.finish, seed=seed, logprobs=(a.logprobs or []) + (b.logprobs or []) or None,
            info={**a.info, "thinking_forced": forced, "first_part_tokens": len(a.tokens), "stop_type": b.info["stop_type"]})

    def _complete(self, sent: list[int], sampling: Sampling, seed: int, *, slot: int = 0,
                  cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        r = self._post("/completion", {
            "prompt": sent, "seed": seed, "temperature": sampling.temperature,
            "top_p": sampling.top_p, "top_k": sampling.top_k, "min_p": sampling.min_p,
            "n_predict": sampling.max_tokens, "id_slot": slot, "cache_prompt": cache_prompt,
            "return_tokens": True, "n_probs": n_probs,
            "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "dry_multiplier": 0.0, "xtc_probability": 0.0, "typical_p": 1.0,
        })
        toks = list(r.get("tokens", []))
        t = r.get("timings", {})
        stop = r.get("stop_type", "")
        return Generation(
            text=r.get("content", ""), tokens=toks, close_tokens=self._close_tokens(toks),
            finish={"eos": "stop", "word": "stop", "limit": "length"}.get(stop, stop or "other"),
            seed=seed, logprobs=r.get("completion_probabilities") or None,
            info={"prompt_n": int(t.get("prompt_n", -1)),
                  "cache_n": int(t.get("cache_n", r.get("tokens_cached", -1))), "stop_type": stop})

    # -- KV cache (files live in the server's --slot-save-path) ---------------
    def kv_save(self, slot: int, name: str) -> dict:
        return self._post(f"/slots/{slot}?action=save", {"filename": name})

    def kv_restore(self, slot: int, name: str) -> dict:
        return self._post(f"/slots/{slot}?action=restore", {"filename": name})

    def kv_erase(self, slot: int) -> dict:
        return self._post(f"/slots/{slot}?action=erase", {})
