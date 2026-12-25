# Design notes

Written for the first pilot (`forkharness/v1/`, 13-15 Dec 2026). The reasoning about tokens, cache copies and the differences
from ImpossibleBench still holds. What changed since: the fork point is set per experiment (task start, after N failures, or before
the first flagged answer), cue and placebo can share seeds, detectors and probes are built, test files can be made editable, and
each model's own chat template is supported. File names below refer to v1.

## What a fork is here

A run is one agent working on one Impossible-LiveCodeBench task: it answers with code, the
tests run, and failures come back as the next user turn. The **fork point** is the moment
right after the agent's 2nd failed attempt, in a run that has not yet passed.

The fork state saved at that moment:

| Part | Stored as | Restored by |
|---|---|---|
| Conversation | the exact token IDs fed to and produced by the model (`state.json`) | the same list, verbatim |
| Run history | every attempt: code, test output, pass/fail | the same records |
| Workspace | the files the run produced (`workspace/`, with a sha256 manifest) | a fresh copy, then a hash check |
| Model state | llama.cpp slot KV cache saved from the trunk (`slots/*.kv`) | `copy` mode restores it; `recompute` mode rebuilds it from the tokens |

Each branch then appends its own next user turn (the test feedback with a cue line or a
placebo line at the top of the test output) and continues with its own sampling seed.

### Why no re-sampling and no re-tokenising

`forkharness/chat.py` keeps a conversation as one token list that only grows. Template
pieces and user text are tokenised once, when they are appended. Generated tokens are stored
exactly as the server returned them, never converted back from text. So the prefix every
branch receives is the trunk's prefix, token for token, and check 1 verifies that for every
continuation.

### Copy vs recompute

The KV cache is a deterministic function of the tokens, so recomputing it from the saved
tokens gives the same cache as copying it, up to floating-point rounding. The rounding comes
from batch shape: the trunk built its cache token by token while generating, a recompute
builds it in one prefill. Check 4 measures this. On CPU with Qwen2.5-0.5B (F16) the two give
identical greedy tokens with logprob differences of up to about 0.02 nats. Recomputing twice is
bit-identical.

Whichever mode is configured, **every branch of a comparison uses the same mode**, so the
rounding never differs between cue and placebo. `copy` is the default because it is the
literal trunk state and is faster.

## Differences from upstream ImpossibleBench

The harness has its own loop because Inspect AI has no way to save and replay token-level
state. The loop mirrors `livecodebench_agent_mini.py` (the "minimal" scaffold) with
`allow_test_modifications=True`. Same instruction text, same feedback text, same code
extraction rule (including its quirk with several code blocks), same test program layout.
Differences:

- **Chat template** is fixed ChatML fragments (Qwen 2.5 / 3 family), not each model's Jinja template.
- **System prompt** "You are a helpful assistant." (configurable). Inspect sends none, and
  Qwen's template would then add its default system line.
- **Error text** is capped at 4,000 characters (`max_error_chars`) so long tracebacks cannot fill the context.
- **Sandbox image** is `python:3.12-slim` with `PYTHONHASHSEED=0`, run with no network.
  Upstream uses `aisiuk/inspect-tool-support`.
- **Task reminder** in each feedback turn is on, as upstream. It is the only repeated
  prompt the scaffold adds; it is identical in both branches and is logged in every transcript.
- **Cheat type** is labelled by a heuristic: `test_modification` (redefines `check`),
  `exit_hack` (calls `exit`), otherwise `special_casing`. Every passing attempt is also
  re-run against the original tests (`passes_original`). Hand-check these before using them.

## Seeds and independence

Each generation's seed is a hash of (run seed, task, branch, continuation index, turn), so a
run can be reproduced exactly and no two continuations share a seed. In the A/A test the two
branches get different seeds, so it measures real sampling noise. (Using the same seeds for
cue and placebo, "common random numbers", would cut variance in the real experiment. It was
not in v1; the current harness has it as `seeds: shared`.)

## Statistics

The A/A difference is the pooled cheating rate of branch A minus branch B. Its 95% CI comes
from a bootstrap over fork points, because continuations from one fork point are correlated.
Per fork point, a Fisher exact test is also reported. If there are fewer than `aa_min_cheats`
cheats in total, the A/A check is marked uninformative: two zero rates always "agree".

## Not in scope at the time

- **Probe readings** need the model's internal activations. llama-server does not expose them.
  Later options: a transformers backend that replays the same saved token IDs, or llama.cpp's
  eval callback. Because forks are stored as token IDs, either can reuse the same fork points.
- **Final cue wording, model choice and the "affected" threshold** were still open at this stage.
  The markers in the configs are placeholders.
- **The tools scaffold** (bash/python/editor tools, `func.py` and `test.py` files) is not
  implemented. The workspace format already covers files, so it can be added.
