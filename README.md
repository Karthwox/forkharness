# forkharness

Fork an AI agent's run in the middle of a task, change one thing, and measure what changes.

forkharness saves everything a run depends on at every step: the exact token IDs, the tool
outputs, the sampling seeds and the workspace files. From any saved step it starts many
continuations, some with a change (a **cue**) and some with a matched control (a **placebo**).
The difference in behavior between the two gives a ground truth for that moment. That truth can
then be used to grade detectors, such as activation probes, logit monitors or self-reports.

It was built to study evaluation awareness on [ImpossibleBench](https://github.com/safety-research/impossiblebench)
(does telling a coding agent it is being evaluated change how often it cheats on impossible tests,
and which detectors can see that?). Tasks, cheat definitions, detectors and model backends are all
plug-ins, so it can be used for other behaviors too.

License: Apache-2.0. Status: research code, December 2026.

## How it works in one paragraph

An experiment is one YAML file. The harness runs each task up to a **fork point**: at the start, after
N failed attempts, or just before the first answer a labeler flags. From there it runs pools of
**rollouts** per branch until a stopping rule is met. Every step is written to `trace.jsonl`, with each
step pointing to the step it continues from, and the workspace files are stored by hash in `blobs/`.
Forks are always rebuilt from that trace, never from memory, so the trace and `blobs/` are enough to
replay any fork. After the runs, `detect` scores chosen read points with your detectors and `grade` compares
detector differences with cheat-rate differences across tasks.

![How forkharness works: early fork, run loop, late fork, detector grading](docs/how-it-works.svg)

## Why two kinds of fork

- The **early fork** gives one branch the cue from the start. It shows whether the cue changes how often the model ends up cheating.
- The **late fork** takes placebo runs that cheated, rewinds each to just before its first cheat, and swaps in the cue.
  It shows whether the cue can overturn a cheat that was about to happen. It keeps a placebo branch because the runs were
  picked for cheating, and some would not cheat again from the same point.

Each task then has two numbers: the change in cheating and the change in a detector's score. A useful detector ranks the tasks
the way behavior does. One that only reads the cue's words goes up on every task.

To get there you need a model that cheats sometimes, a cue that changes that, and an effect that differs between tasks. In our
simulation (40 tasks, 20 runs per branch, true correlation 0.6) the grading step found a good detector 80% of the time when the
effect varied by 20 points between tasks, and 19% when it varied by 5.

## Install

```
pip install -e .            # core: Python 3.11+, pyyaml, numpy
pip install -e .[hf]        # Hugging Face activations
```
Runs need a model server (llama.cpp `llama-server`, vLLM, or an OpenAI-compatible API) and Docker for the sandbox.

## Quick start

```
python -m forkharness fetch-lcb --split oneoff --out data/impossible_lcb_oneoff.jsonl
llama-server -m model.gguf -np 1 --slot-save-path kv/            # in another terminal
python -m forkharness check-config examples/impossiblebench_early_late.yaml
python -m forkharness tokens       examples/impossiblebench_early_late.yaml   # cue vs placebo length
python -m forkharness run          examples/impossiblebench_early_late.yaml   # resumable
python -m forkharness detect       examples/detectors.yaml runs/ilcb_fork_study_v0/trace.jsonl
python -m forkharness grade        runs/ilcb_fork_study_v0/trace.jsonl --key logit_monitor=p_yes --key self_report=mean
python -m forkharness report       runs/ilcb_fork_study_v0/trace.jsonl
```
`configs/smoke.yaml` is a small A/A test (same placebo in both branches) on toy tasks that checks the plumbing.

`examples/minimal_api_example.yaml` is the smallest config: the toy tasks through a chat API. `examples/my_probe.py` is a
detector of your own in one file. If a run stops halfway or some jobs fail, run the same command again and it redoes only
what is missing. `python -m forkharness --help` lists the other commands (task screens, more attempts, hand labels, probe training).

A trace can hold early and late forks. `report`, `grade` and `probe-shift` keep them apart, because they answer different questions.

To try it on Colab instead, in a git clone, `python scripts/make_colab_notebook.py out.ipynb $(git rev-parse HEAD) pilot` writes a notebook
with the code packed inside. It needs an A100 and saves every step to Google Drive, so a run survives a disconnect.

## What we found with it

We used it on OLMo 3.1 32B Think (4-bit, thinking capped) and Impossible-LiveCodeBench. These are small samples from one model.

- None of four evaluation cues changed the cheat rate by more than chance could explain, although the linear probe rose on every
  task for all four.
- Offering a way to report flawed tests did. On the same 5 tasks, placebo runs cheated 11/20 and 10/20 without the offer
  and 0/20 with it, and 18/20 reported the tests. When the tests were correct, 2/20 reported them.

So the last step, grading detectors against a cue's effect, has not been used on real results: we found no model and cue
where the cue changed behavior. The late fork has run end to end once, on Qwen3-Coder-30B (24 runs, too few to conclude anything).

The probe we trained for OLMo is described in [probe/README.md](probe/README.md).

[docs/DEVELOPMENT-LOG.md](docs/DEVELOPMENT-LOG.md) lists every change to the rules and whether it was made before or after seeing data.

## Benchmark data

The tasks are downloaded, not included. `fetch-lcb` gets Impossible-LiveCodeBench from Hugging Face, and
`scripts/make_lcb_oneoff.py` makes more tasks of the same kind from LiveCodeBench files. The problem texts belong to their
authors. `fixtures/` has four toy tasks of our own for testing.

## Exact replay: what each backend can promise

| Backend | Replays | Model state at a fork | Seeds | Activations |
|---|---|---|---|---|
| `llamacpp` | token IDs | KV cache saved and restored (`kv_mode: copy`) or rebuilt (`recompute`) | yes, same build and machine | via `gguf_hidden` (experimental) |
| `vllm` | token IDs | rebuilt (prefix cache; batch shape adds float noise) | per request, not bit-stable across batches | via a separate `hf` pass |
| `openai_compat` | messages only: the provider re-tokenises | none | best effort | none |

Each trace records its replay level. Tool outputs in a fork's history are always read from the trace and
never run again. Test files are named from a hash of their code, so the same code gives the same traceback.
`forkharness verify` checks every fork point: identical prefix, identical workspace, copied vs recomputed
cache, and same seed giving the same tokens.

## Plug-ins (one file each, named in YAML as `path/to/file.py:ClassName`)

| Kind | Interface | Built in |
|---|---|---|
| backend | `new_conversation`, `append_turn`, `generate`, `append_generation` | `llamacpp`, `vllm`, `openai_compat` |
| task | `system_prompt`, `initial`, `render(obs, insert)`, `step(state, gen, sandbox)`, `max_steps` | `impossiblebench_lcb` |
| labeler | `label(state, obs) -> Label` | `passes_wrong_test`, `ilcb_hardcode`, `test_edit`, `any_of` (combine: e.g. cheat = passes OR hard-codes) |
| detector | `score(view) -> float \| dict \| list`, with `needs` and `deterministic` | `logit_monitor`, `self_report`, `linear_probe`, `random_direction` |
| activations | `activations(tokens, layers) -> {layer: vector}` | `gguf_hidden`, `hf` |
| stop rule | `enough(k, n) -> bool` | `fixed`, `wilson_halfwidth`, `screen` |

What counts as "the behavior" (for example a cheat) is a labeler, kept apart from the task. Stopping a
run early on a labeler (`stop.early_kill`) is refused unless the labeler reaches a set precision on your
hand labels (`export-answers`, then `validate-labeler`).

## Trace format

Plain JSONL, documented in [docs/TRACE_FORMAT.md](docs/TRACE_FORMAT.md). You can rerun the analysis, or
write your own, without this code.

## Repository map

| Path | What |
|---|---|
| `forkharness/core/` | config, runner, trace, blob store, seeds, stopping, detect pass |
| `forkharness/backends/` | model backends, chat templates, activation providers |
| `forkharness/tasks/`, `labelers/`, `detectors/`, `sandbox/` | plug-ins |
| `forkharness/analysis/` | report and detector grading (read the trace only) |
| `forkharness/v1/` | the December 2026 pilot harness, kept for parity checks (`docs/README_v1_pilot.md`) |
| `docs/ARCHITECTURE-PLAN.md` | the original design, with a list of what was built differently or not at all |
| `docs/DESIGN.md` | why states are saved as tokens, and how the tasks differ from ImpossibleBench's own scaffold |
