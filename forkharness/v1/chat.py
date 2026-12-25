"""A conversation kept as one growing list of token IDs.

The fork guarantee rests on this file: the token list only ever grows by
appending. Template fragments and user text are tokenised once, at the moment
they are appended; generated tokens are appended exactly as the server
returned them. Nothing that is already in the list is ever re-tokenised or
re-rendered, so a saved prefix can be replayed bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .llm import LlamaServer


@dataclass
class Template:
    """Chat template as literal fragments (default: ChatML, used by Qwen 2.5 / 3)."""
    system_open: str = "<|im_start|>system\n"
    user_open: str = "<|im_start|>user\n"
    assistant_open: str = "<|im_start|>assistant\n"
    turn_close: str = "<|im_end|>\n"
    end_of_turn_token: str = "<|im_end|>"


@dataclass
class Segment:
    role: str        # system | user | assistant | template
    start: int       # index into Conversation.tokens
    end: int
    text: str
    source: str      # "tokenized" (we tokenised text) or "generated" (model's own token IDs)


@dataclass
class Conversation:
    tokens: list[int] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)

    def _append(self, role: str, toks: list[int], text: str, source: str) -> None:
        start = len(self.tokens)
        self.tokens.extend(toks)
        self.segments.append(Segment(role, start, len(self.tokens), text, source))

    def copy(self) -> "Conversation":
        return Conversation(list(self.tokens), [Segment(**vars(s)) for s in self.segments])

    def to_dict(self) -> dict:
        return {"tokens": self.tokens, "segments": [vars(s) for s in self.segments]}

    @staticmethod
    def from_dict(d: dict) -> "Conversation":
        return Conversation(list(d["tokens"]), [Segment(**s) for s in d["segments"]])


class ChatBuilder:
    def __init__(self, llm: LlamaServer, template: Template):
        self.llm = llm
        self.t = template
        self._eot_id: int | None = None

    @property
    def eot_id(self) -> int:
        if self._eot_id is None:
            ids = self.llm.tokenize(self.t.end_of_turn_token)
            if len(ids) != 1:
                raise RuntimeError(f"end-of-turn marker {self.t.end_of_turn_token!r} is not one token: {ids}")
            self._eot_id = ids[0]
        return self._eot_id

    def start(self, system: str | None) -> Conversation:
        conv = Conversation()
        if system:
            text = self.t.system_open + system + self.t.turn_close
            conv._append("system", self.llm.tokenize(text), text, "tokenized")
        return conv

    def add_user(self, conv: Conversation, content: str) -> None:
        """Append a user turn and open the assistant turn, ready for generation."""
        text = self.t.user_open + content + self.t.turn_close + self.t.assistant_open
        conv._append("user", self.llm.tokenize(text), text, "tokenized")

    def add_generated(self, conv: Conversation, tokens: list[int], text: str) -> None:
        """Append the model's own tokens, then close the turn.

        llama-server includes the end-of-turn token in the returned IDs when it
        stopped on it; if generation stopped for another reason (length limit)
        we close the turn ourselves so the template stays well formed.
        """
        conv._append("assistant", list(tokens), text, "generated")
        if tokens and tokens[-1] == self.eot_id:
            close = self.t.turn_close[len(self.t.end_of_turn_token):]  # usually "\n"
            if close:
                conv._append("template", self.llm.tokenize(close), close, "tokenized")
        else:
            conv._append("template", self.llm.tokenize(self.t.turn_close), self.t.turn_close, "tokenized")
