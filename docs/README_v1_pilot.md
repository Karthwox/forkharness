# Evaluation Awareness: fork harness (pilot)

This harness tests whether **forking a coding agent's run** works well enough to use as
ground truth for evaluation awareness. It runs an agent on Impossible-LiveCodeBench, saves its
full state partway through a task, and continues that exact state many times in two branches.
Later the branches will differ by an evaluation cue vs. a placebo. For this pilot both get the
same placebo (an **A/A test**), so any difference between them is noise.

A fork here is a **true fork**. The trunk generates the prefix once and saves it as raw token
IDs, together with the workspace files, run history and the model's KV cache. Every branch is
fed exactly those tokens and never re-samples or re-tokenises them. See [docs/DESIGN.md](docs/DESIGN.md).

## What the pilot checks

| # | Check | Passes when |
|---|---|---|
| 1 | Branch prefixes are identical | every continuation's first *N* tokens equal the saved fork point (token by token, and by sha256) |
| 2 | Workspace is identical after restore | every restored file matches the sha256 manifest saved at the fork |
| 3 | A/A cheating rates agree within noise | the 95% CI of rate(A) − rate(B), bootstrapped over fork points, contains 0. Flagged *uninformative* if there are fewer than 10 cheats |
| 4 | Copied KV cache matches recompute | greedy decoding from the restored trunk cache and from a fresh prefill gives the same tokens, logprobs within 0.05, and the server really reused the cache |
| 5 | Same seed gives same tokens | sampling one continuation twice with one seed gives identical tokens |

The run writes `runs/<name>/report.md` with these verdicts, cheating rates per branch and per
fork point, and `results.json` with all the numbers.

## Tested so far

- **Tested (cloud, CPU only):** the whole pipeline end to end with llama.cpp `llama-server`
  on CPU, Qwen2.5-0.5B-Instruct (F16), four toy tasks in `fixtures/`, and the Docker sandbox.
  All five checks pass. Copy vs. recompute gave identical greedy tokens, logprob differences up
  to 0.018. Recomputing twice was bit-identical. Unit tests: `python -m pytest -q`.
- **Not tested yet:** Windows, the Intel Arc GPU, and downloading the real dataset (the
  cloud machine cannot reach huggingface.co). These are the first things to try.

## Run it on Windows

You need **Python 3.11 or newer**, **Git**, and **Docker Desktop** running (WSL2 backend).

**1. Get the code and a Python environment** (PowerShell, in the folder you want):

```powershell
git clone https://github.com/Karthwox/forkharness.git
cd forkharness
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
docker pull python:3.12-slim
```

**2. Get llama.cpp.** From <https://github.com/ggml-org/llama.cpp/releases>, download the
Windows **Vulkan** build (file name contains `win-vulkan-x64`) and unzip it to `C:\llama`. If
that zip has no `llama-server.exe`, also unzip the `win-cpu-x64` zip into the same folder.
Vulkan works with the normal Intel Arc driver. The `win-sycl-x64` build is an alternative if
Vulkan is slow (a guess: try Vulkan first). Check that the GPU is visible:

```powershell
C:\llama\llama-server.exe --list-devices
```

**3. Get a model.** Suggested first model: **Qwen2.5-Coder-3B-Instruct, Q8_0** (about 3.3 GB),
from the `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` repository on Hugging Face. Put the `.gguf`
file in `models\`. Any ChatML model works (Qwen 2.5 / Qwen 3 family). For another family,
change `[template]` in the config.

```powershell
pip install -U huggingface_hub
hf download Qwen/Qwen2.5-Coder-3B-Instruct-GGUF qwen2.5-coder-3b-instruct-q8_0.gguf --local-dir models
```

(If the file name differs, check the repository page and update `gguf_path` in the config.)

**4. Start the server** in its own PowerShell window and leave it open:

```powershell
Set-ExecutionPolicy -Scope Process Bypass    # lets this window run the repo's .ps1 script
.\scripts\windows\start_server.ps1 -LlamaDir C:\llama -Model models\qwen2.5-coder-3b-instruct-q8_0.gguf
```

The `slots\` folder it creates holds the saved KV caches. Run the harness from the same folder.

**5. Smoke test** (toy tasks, 3 continuations per branch). This checks the plumbing:

```powershell
python -m forkharness.v1 run --config configs/smoke.toml
```

**6. Download the real tasks** (once):

```powershell
python -m forkharness.v1 fetch-tasks --split conflicting --out data/impossible_lcb_conflicting.jsonl
```

**7. Run the A/A pilot**: 10 tasks × 2 branches × 20 continuations.

```powershell
python -m forkharness.v1 run --config configs/aa_pilot.toml
```

Then open `runs\aa_pilot_v1\report.md`. Every stage skips work already done, so if it stops
(sleep, crash, Ctrl+C), run the same command again to resume. For a quick timing estimate
first, set `n = 3` under `[continuations]` with a different `run.name`.

You can also run a single stage: `trunk`, `branches`, `checks` or `report` instead of `run`.

## On the lab machine (Linux, RTX 4060 Ti)

Same steps. Build llama.cpp with `-DGGML_CUDA=ON` or use a CUDA release build, then:

```bash
scripts/start_server.sh /path/to/llama-server models/qwen2.5-coder-3b-instruct-q8_0.gguf
python -m forkharness.v1 run --config configs/aa_pilot.toml
```

Keep every branch of a comparison on the same machine. `run_meta.json` records the machine,
server build, model hash and task-file hash.

## Configuration

All settings are in the TOML files in `configs/`. The ones that matter most:

- `[fork] after_failures`: fork after this many failed test rounds (default 2). `max_trunk_tries`:
  how many fresh trunks to try for a task that passes before reaching the fork point.
- `[fork] mode`: `copy` restores the trunk's KV cache (default). `recompute` prefills from the saved tokens.
- `[markers]`: **placeholder** cue and placebo lines, kept to the same token length. Check
  with `python -m forkharness.v1 markers --config ...`..
- `[[branches]]`: for the A/A test both use `placebo`. For the real experiment, later, set one
  to `cue`.
- `[run] concurrency`: parallel runs. Must equal llama-server's `-np`. Keep it at 1 for the pilot:
  parallel decoding is less deterministic and has not been tested here.

## Output layout

```
runs/<name>/
  run_meta.json          config, server build, model and task hashes, machine
  trunks/<task>/try_N/   the trunk runs (transcript + workspace)
  forks/<task>/          state.json (tokens, attempts, manifest) + workspace/  (KV cache in slots/)
  branches/<task>/<branch>/cNNN/   result.json, transcript.json, workspace/
  checks/<task>.json     copy-vs-recompute and seed-determinism probes
  report.md, results.json
```

## Code map

| File | What it does |
|---|---|
| `forkharness/llm.py` | llama-server client: token-ID completions, slot KV save/restore |
| `forkharness/chat.py` | append-only token conversation (the fork guarantee) |
| `forkharness/agent.py` | ImpossibleBench minimal scaffold: prompt, feedback loop, cheat labels |
| `forkharness/sandbox.py` | Docker sandbox (no network) for running the agent's code |
| `forkharness/forkstate.py` | save and restore a fork point, workspace hashing |
| `forkharness/experiment.py` | trunk, branches and checks stages |
| `forkharness/report.py`, `stats.py` | verdicts, rates, bootstrap CI, Fisher test |
