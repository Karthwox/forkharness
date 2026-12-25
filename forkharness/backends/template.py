"""Chat templates as literal fragments, so a conversation can only grow by appending.

Jinja chat templates may re-render earlier turns differently; fixed fragments cannot.
Default is ChatML (Qwen 2.5 / 3). For thinking-off Qwen3 set assistant_open to
"<|im_start|>assistant\n<think>\n\n</think>\n\n".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Template:
    system_open: str = "<|im_start|>system\n"
    user_open: str = "<|im_start|>user\n"
    role_open: str = "<|im_start|>{role}\n"      # any other role, e.g. a separate harness/system message
    assistant_open: str = "<|im_start|>assistant\n"
    side_assistant_open: str | None = None       # how a detector's side question opens the answer; thinking models
                                                 # need "...<think>\n\n</think>\n\n" or the first token is a thought
    turn_close: str = "<|im_end|>\n"
    system_close: str | None = None              # if the system turn ends differently (OLMo 3 adds a functions note)
    end_of_turn_token: str = "<|im_end|>"
