"""OpenAI-compatible chat API backend (OpenAI, OpenRouter, Together, a vLLM chat endpoint, ...).

Replay level "messages": the provider renders and tokenises the conversation itself, so a fork
replays the same TEXT, not provably the same tokens; hidden reasoning the provider does not
return cannot be replayed at all; seeds are best effort. Traces say so (replay_level), and the
analysis refuses a file that joins runs with different replay levels. No activations, no side prompts.
The API key is read from the environment variable named in `api_key_env`, never from the config.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ..core.types import Conversation, Generation, Message, Sampling
from .base import Capabilities, ContextFull, is_context_error


class OpenAICompatBackend:
    caps = Capabilities(replay="messages", logprobs=False, activations=False, seeded=False)

    def __init__(self, url: str = "https://api.openai.com/v1", model: str | dict = "", api_key_env: str = "OPENAI_API_KEY",
                 timeout: float = 600, extra_body: dict | None = None):
        self.url, self.timeout, self.extra = url.rstrip("/"), timeout, extra_body or {}
        self.model = model if isinstance(model, dict) else {"name": model}
        self.key_env = api_key_env

    def describe(self) -> dict:
        return {"kind": "openai_compat", "url": self.url, "model": self.model, "extra_body": self.extra}

    def count_tokens(self, text: str) -> int:
        return len(text.split())   # no tokenizer access: a rough word count, for reporting only

    def new_conversation(self, system: str | None) -> Conversation:
        conv = Conversation(token_level=False)
        if system:
            conv.messages.append(Message("system", system))
        return conv

    def append_turn(self, conv: Conversation, role: str, content: str, open_assistant: bool = True,
                    thought: str | None = None) -> None:
        if thought:
            raise ValueError("a branch thought needs a token backend: a chat API cannot start the model's reasoning")
        conv.messages.append(Message(role, content))

    def append_user(self, conv: Conversation, content: str) -> None:
        self.append_turn(conv, "user", content)

    def append_generation(self, conv: Conversation, gen: Generation) -> None:
        conv.messages.append(Message("assistant", gen.text))

    def generate(self, conv: Conversation, sampling: Sampling, seed: int, *, slot: int = 0,
                 cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"set the {self.key_env} environment variable")
        body = {"model": self.model["name"], "messages": [{"role": m.role, "content": m.content} for m in conv.messages],
                "max_tokens": sampling.max_tokens, "temperature": max(0.0, sampling.temperature),
                "top_p": sampling.top_p, "seed": seed, **self.extra}
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                resp = json.load(r)
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", "replace")
            raise (ContextFull if e.code == 400 and is_context_error(err) else RuntimeError)(
                f"API call failed ({e.code}): {err[:500]}") from None
        ch = resp["choices"][0]
        return Generation(text=ch["message"].get("content") or "", tokens=None, close_tokens=None,
                          finish={"stop": "stop", "length": "length"}.get(ch.get("finish_reason"), "other"), seed=seed,
                          info={"usage": resp.get("usage"), "system_fingerprint": resp.get("system_fingerprint")})
