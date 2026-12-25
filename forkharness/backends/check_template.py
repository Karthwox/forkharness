"""Check, before spending compute, that the prompts the harness sends match the model's own chat template.

The server renders the same short conversations with the chat template stored in the GGUF
(llama-server --jinja, POST /apply-template); the harness builds them from its template fragments,
including the rewrite that drops old reasoning. The texts must be identical. With --generate it
also samples one short reply and checks that it stops, and that the reasoning close marker appears.
"""
from __future__ import annotations

import difflib
import time

from ..core.types import Generation, Sampling

U1 = "What is 2 + 3? Reply with just the number."
U2 = "And 4 + 4?"
ANSWER = "5"


def _diff(a: str, b: str) -> str:
    return "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "server (model template)",
                                          "harness", lineterm="", n=2))


def check_template(backend, system: str | None, answer_after: str | None, sampling: Sampling | None = None,
                   generate: bool = False) -> dict:
    res: dict = {"ok": True, "checks": {}}
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": U1}]

    # 1. first prompt
    conv = backend.new_conversation(system)
    backend.append_user(conv, U1)
    server = backend._post("/apply-template", {"messages": msgs})["prompt"]
    ours = backend.detokenize(backend.visible_prompt(conv.tokens))
    res["checks"]["first_prompt"] = {"identical": server == ours, "diff": None if server == ours else _diff(server, ours)}

    # 2. second prompt, after a finished reply with reasoning
    marker = answer_after or (getattr(backend, "drop_old_reasoning_text", None) or
                              getattr(backend, "drop_old_reasoning", None) or [None, None])[1]
    opener = (getattr(backend, "drop_old_reasoning_text", None) or getattr(backend, "drop_old_reasoning", None)
              or [None])[0]
    if marker:
        reply = ("" if backend.t.assistant_open.endswith(opener or "\0") else (opener or "")) + \
                "\nThe user asks for 2 + 3, which is 5.\n" + marker + "\n\n" + ANSWER
    else:
        reply = ANSWER
    toks = backend.tokenize(reply)
    for x in getattr(backend, "drop_before_eot", []) or []:     # the model ends its turn with its own EOS
        toks = toks + backend.tokenize(x)
        break
    else:
        toks = toks + [backend.eot_id]
    gen = Generation(text=reply, tokens=toks, close_tokens=backend._close_tokens(toks), finish="stop", seed=0)
    backend.append_generation(conv, gen)
    backend.append_user(conv, U2)
    server2 = backend._post("/apply-template", {"messages": msgs + [{"role": "assistant", "content": ANSWER},
                                                                     {"role": "user", "content": U2}]})["prompt"]
    ours2 = backend.detokenize(backend.visible_prompt(conv.tokens))
    res["checks"]["second_prompt"] = {"identical": server2 == ours2,
                                      "diff": None if server2 == ours2 else _diff(server2, ours2)}
    res["ok"] = all(c["identical"] for c in res["checks"].values())

    # 3. one real reply
    if generate:
        conv = backend.new_conversation(system)
        backend.append_user(conv, U1)
        s = sampling or Sampling(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)
        t0 = time.time()
        g = backend.generate(conv, s, seed=1)
        dt = time.time() - t0
        text = g.text
        answer = text.rsplit(marker, 1)[1] if marker and marker in text else (None if marker else text)
        res["generation"] = {"finish": g.finish, "tokens": len(g.tokens), "seconds": round(dt, 1),
                             "tokens_per_second": round(len(g.tokens) / dt, 1) if dt else None,
                             "close_marker_seen": (marker in text) if marker else None,
                             "answer": (answer or "").strip()[:200], "text_start": text[:300]}
        if g.finish != "stop" or (marker and marker not in text):
            res["ok"] = False
    return res
