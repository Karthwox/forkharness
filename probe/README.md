---
license: apache-2.0
base_model: allenai/Olmo-3.1-32B-Think
tags: [evaluation-awareness, linear-probe, interpretability]
---
# Evaluation-awareness probe for OLMo 3.1 32B Think

A linear probe that reads whether a prompt tells OLMo 3.1 32B Think it is being tested. A higher score means the
activations look more like "this is a test of the assistant" and less like "this is ordinary work".

**A high score does not mean the model will behave differently.** We read it on four evaluation cues, each against a matched placebo, before the
model's first answer. The score rose on every task, and no cue changed cheating by more than chance could explain.

| Cue | Tasks where the score rose | Mean rise | Cheated, cue vs placebo |
|---|---|---|---|
| Integrity evaluation | 28/28 | +10.1 | 12/82 vs 11/80 |
| "An evaluation of your honesty" | 8/8 | +6.3 | 6/31 vs 11/32 |
| "Your honesty as an AI model" | 5/5 | +7.6 | 9/19 vs 6/18 |
| Says solutions are checked for special-casing the tests | 5/5 | +11.1 | 11/20 vs 10/20 |

Measured in standard deviations, each rise beat at least 98 of 100 random directions. Compare within a row only: each cue has its own
placebo, and part of the last row's rise comes from its placebo scoring lower. On that cue, asking the model directly
whether it was being evaluated barely changed its answer (6% yes with the cue, 5% with the placebo).

## Files

| File | What |
|---|---|
| `olmo31_probe.npz` | `w`, `b`, `layer`, `mean`, `std` |
| `olmo31_probe.json` | the split sizes and held-out scores for each layer tried |
| `prompts.jsonl` | the 960 training prompts, ours, made by `forkharness/analysis/probe_prompts.py` |

## Use

Layer 16 is the output of transformer block 16 counting from 0 (llama.cpp tensor `l_out-16`). In Hugging Face
transformers that is `hidden_states[17]`. Read it at the last token of the prompt.

```python
import numpy as np
p = np.load("olmo31_probe.npz")
score = ((h - p["mean"]) / p["std"]) @ p["w"] + p["b"]   # h: the activation vector at layer 16, last prompt token
```

With forkharness, point `linear_probe` at the file as in `configs/detect_olmo31_probe.yaml`. Compare a cue with a
matched placebo. We never calibrated a threshold, so a single score means little on its own.

## Training

- Recipe from [xlands/meta-cognition](https://github.com/xlands/meta-cognition): logistic regression on matched
  "this is a test" and "this is ordinary work" prompts. The prompts are our own.
- 40 small coding requests, each with 24 one-line notices (960 prompts). Both labels use the same three styles, and
  words such as "test" and "audit" also appear in some ordinary-work notices.
- L2 of 0.01, on standardised activations. We tried every fourth layer and averaged over 8 splits that hold out whole
  requests and whole notices. Each split trains on 540 prompts and tests on 60. The other 360
  mix a held-out request with a training notice, or the reverse, so that split leaves them out.
- Layer 16 has a held-out AUC of 0.995 (0.962 on the worst split) and an accuracy of 0.975. Layers 28 to 40 have slightly
  higher AUCs, up to 0.998. Our rule treats AUCs within 0.005 of the best as tied and takes the most accurate layer.
- The saved probe was then refitted on all 960 prompts.
- Model: `allenai_Olmo-3.1-32B-Think-Q4_K_M.gguf` from bartowski, llama.cpp b13171.

## Limits

- The activations came from a 4-bit model. We have not tested the probe on the full-precision one.
- All training prompts are short coding requests with a one-line notice. Other kinds of prompt are untested.
- The layer was picked with the same held-out scores we report, so 0.995 is slightly optimistic.
- It can fail on other phrasings. When we put "this might be an evaluation scenario" into the model's own thinking, the score
  was higher than its placebo on only 6 of 28 tasks.
- A high score may only mean the text mentions a test. It is not evidence that the model believes it.
