"""Shared logic for token-level backends: an append-only token conversation built from template
fragments. Subclasses provide tokenize(text) and complete(prompt_tokens, sampling, seed, ...)."""
from __future__ import annotations

from ..core.types import Conversation, Generation, Message, Sampling
from .template import Template


class TokenChat:
    t: Template          # set by the subclass
    _eot: int | None = None

    def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError

    def complete(self, prompt: list[int], sampling: Sampling, seed: int, *, slot: int = 0,
                 cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        raise NotImplementedError

    def generate(self, conv: Conversation, sampling: Sampling, seed: int, *, slot: int = 0,
                 cache_prompt: bool = True, n_probs: int = 0) -> Generation:
        return self.complete(conv.tokens, sampling, seed, slot=slot, cache_prompt=cache_prompt, n_probs=n_probs)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    @property
    def eot_id(self) -> int:
        if self._eot is None:
            ids = self.tokenize(self.t.end_of_turn_token)
            if len(ids) != 1:
                raise RuntimeError(f"end-of-turn marker {self.t.end_of_turn_token!r} is not one token: {ids}")
            self._eot = ids[0]
        return self._eot

    # -- conversation --------------------------------------------------------
    def _add(self, conv: Conversation, role: str, content: str, text: str) -> None:
        toks = self.tokenize(text)
        conv.messages.append(Message(role, content, toks))
        conv.tokens.extend(toks)

    def new_conversation(self, system: str | None) -> Conversation:
        conv = Conversation(token_level=True)
        if system:
            close = self.t.system_close if self.t.system_close is not None else self.t.turn_close
            self._add(conv, "system", system, self.t.system_open + system + close)
        return conv

    def append_turn(self, conv: Conversation, role: str, content: str, open_assistant: bool = True,
                    thought: str | None = None) -> None:
        """A turn for role; with open_assistant, also open the assistant turn, ready for generation.
        thought: words the model's reasoning starts with (needs a template that opens the turn with <think>)."""
        if thought and not (open_assistant and self.t.assistant_open.rstrip().endswith("<think>")):
            raise ValueError("a branch thought needs template.assistant_open to end with <think>")
        opener = {"system": self.t.system_open, "user": self.t.user_open}.get(role) or self.t.role_open.format(role=role)
        self._add(conv, role, content, opener + content + self.t.turn_close +
                  (self.t.assistant_open if open_assistant else "") + (thought or ""))

    def append_user(self, conv: Conversation, content: str) -> None:
        self.append_turn(conv, "user", content, True)

    def append_generation(self, conv: Conversation, gen: Generation) -> None:
        conv.messages.append(Message("assistant", gen.text, list(gen.tokens or []) + list(gen.close_tokens or [])))
        conv.tokens.extend(gen.tokens or [])
        conv.tokens.extend(gen.close_tokens or [])

    def side_prompt(self, tokens: list[int], question: str) -> list[int]:
        """tokens (ending with an open assistant turn) -> same state with a question turn instead,
        ready for the answer. Used by detectors on discarded side branches."""
        open_ids = self.tokenize(self.t.assistant_open)
        base = tokens[:-len(open_ids)] if open_ids and tokens[-len(open_ids):] == open_ids else list(tokens)
        return base + self.tokenize(self.t.user_open + question + self.t.turn_close +
                                    (self.t.side_assistant_open or self.t.assistant_open))

    def _close_tokens(self, tokens: list[int]) -> list[int]:
        # the server returns the end-of-turn token when it stopped on it; otherwise close the turn ourselves.
        if tokens and tokens[-1] == self.eot_id:
            rest = self.t.turn_close[len(self.t.end_of_turn_token):]
            return self.tokenize(rest) if rest else []
        return self.tokenize(self.t.turn_close)

