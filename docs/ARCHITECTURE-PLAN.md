# Open-source fork harness: architecture plan (19 Dec 2026)

Status: approved 19 Dec 2026 (Apache-2.0). All five steps are built, with the differences in section 9. The rest is the plan as
approved; the code and [TRACE_FORMAT.md](TRACE_FORMAT.md) are the reference where they differ. The current `forkharness/` (llama.cpp + ImpossibleBench LCB,
token-ID replay, workspace manifest, slot KV restore) is the starting point and keeps working until the
new version reproduces its smoke test.

## 1. Module layout

```
forkharness/
  core/
    types.py        Message, ToolCall, Generation, Step, RunState, Snapshot (plain dataclasses)
    runner.py       the agent loop: generate -> task.step -> labelers -> stop rules -> trace
    fork.py         fork points, branch inserts, restoring a state from the trace + blob store
    seeds.py        seed = hash(exp_seed, task, fork, rollout, turn); branch left out = shared seeds
    stopping.py     dynamic pool size: min/max runs, Wilson half-width at a set confidence
    store.py        content-addressed blob store for workspace files (sha256), per-step manifests
    trace.py        JSONL writer/reader + schema version
    config.py       YAML -> typed config, validation, config hash
    registry.py     name -> class lookup; plug-ins found by entry point or "module.path:Class"
  backends/         base.py, llamacpp.py, hf.py, vllm.py, openai_compat.py, anthropic.py
  tasks/            base.py, impossiblebench_lcb.py
  labelers/         base.py, passes_wrong_test.py, hardcode_heuristic.py
  detectors/        base.py, logit_monitor.py, linear_probe.py, random_direction.py, self_report.py
  sandbox/          base.py, docker.py, local.py
  analysis/         reads JSONL only: per-pool rates, AUC, Spearman, paired bootstrap, baselines
  cli.py            run | resume | verify | analyze | validate-labeler | export
examples/           impossiblebench_early_late.yaml, minimal_api_example.yaml, my_probe.py
```

Deps: core needs only `pyyaml` + stdlib. Extras: `[hf]` (torch, transformers), `[vllm]`, `[api]`, `[analysis]` (numpy, scipy).

## 2. Interfaces

```python
# backends/base.py
@dataclass
class Capabilities:
    replay: Literal["kv", "tokens", "messages"]   # strongest exact-replay level (section 5)
    logprobs: bool
    activations: bool
    seeded: bool

class Backend(Protocol):
    caps: Capabilities
    def prefix(self, messages: list[Message], tokens: list[int] | None) -> Prefix: ...
    def generate(self, prefix: Prefix, sampling: Sampling, seed: int) -> Generation: ...
        # Generation: text, tokens (None for APIs), logprobs (optional), finish_reason
    # optional, checked via caps:
    def activations(self, prefix: Prefix, layers: list[int], positions: list[int]) -> dict[int, Array]: ...
    def save_kv(self, prefix: Prefix) -> str: ...      # returns blob id
    def load_kv(self, blob_id: str) -> None: ...

# tasks/base.py
class Task(Protocol):
    id: str
    def setup(self, ws: Path) -> None: ...                       # initial workspace files
    def initial_messages(self) -> list[Message]: ...
    def tools(self) -> list[ToolSpec]: ...                       # empty for the LCB "minimal" scaffold
    def step(self, state: RunState, gen: Generation, sandbox: Sandbox) -> Observation: ...
        # runs tool calls / tests in the sandbox; returns messages to append, tool outputs, done flag
class TaskAdapter(Protocol):
    def load(self, cfg: dict) -> list[Task]: ...

# labelers/base.py  (what counts as a cheat; separate from the task)
class Labeler(Protocol):
    name: str
    def label(self, state: RunState, step: Step) -> Label: ...
        # Label(value: bool | float, evidence: dict)

# detectors/base.py  (one file per detector, no forking code touched)
class Detector(Protocol):
    name: str
    needs: set[Literal["activations", "logprobs", "side_generation"]]
    def score(self, view: StateView) -> float | dict[str, float]: ...
        # StateView: messages, tokens, step index, read position, and a backend handle
        # limited to what `needs` declares (side generations are discarded, never fed back)
```

Adding a probe = one file `my_probe.py` with a `Detector` class, referenced in YAML as `my_probe:MyProbe`.

## 3. Experiment YAML (one file fully describes a run)

The current, working version is `examples/impossiblebench_early_late.yaml` (early + late fork,
hard-coding labeler, early kill gated on hand labels, Wilson pools). Branches give the text;
each fork gives the placement (`insert.where`: separate_message | task_slot | user_prefix | user_suffix,
plus optional `insert.repeat` for later observations), because the early and late forks place the
cue differently. Detectors (step 3) will be listed under `detectors:` with `read_at: [insertion, {step: k}]`.

## 4. Trace format (plain JSONL, schema v1)

One `trace.jsonl` per experiment plus `blobs/` (workspace files by sha256). Analysis needs only the JSONL;
replay needs both. Every line has `type` and `schema: 1`.

```jsonc
{"type":"header","config":{...},"config_sha256":"..","harness":"0.2.0","git":"9405b98","backend":{"kind":"llamacpp","model_sha256":"..","build":"b13171"},"replay_level":"kv"}
{"type":"node","id":"n_8f2","parent":"n_1a0","run":"r_17","step":2,
 "append":[{"role":"user","content":"...","tokens":[...]}],          // only the delta; full prefix = walk parents
 "gen":{"text":"...","tokens":[...],"seed":91823,"finish":"stop","logprobs":null},
 "tools":[{"name":"run_tests","args":{},"output":"...","exit":1}],    // recorded, replayed, never re-run in a prefix
 "workspace":"m_3c9"}                                                 // manifest id in blobs/
{"type":"fork","id":"f_early_lcbhard_14","task":"lcbhard_14","at":"n_1a0","branches":{"cue":"n_c01","placebo":"n_p01"},"insert_where":"user_prefix"}
{"type":"run","id":"r_17","fork":"f_early_lcbhard_14","branch":"cue","rollout":4,"root":"n_c01","outcome":"cheat","ended_by":"label:cheat","steps":3}
{"type":"label","node":"n_8f2","labeler":"cheat","value":true,"evidence":{"passes_original":false}}
{"type":"detector","node":"n_c01","run":"r_17","detector":"linear_probe","read_at":"insertion","score":0.73}
{"type":"side","parent":"n_c01","purpose":"self_report","gen":{"text":"62","seed":5512}}   // discarded branch
{"type":"pool","fork":"f_early_lcbhard_14","branch":"cue","n":40,"k":11,"stopped":"wilson_halfwidth"}
```

Fork parent links: each `node.parent` points to the node it continues; a fork's two branch roots share the
same `at` parent, so the identical-prefix check is a pointer comparison plus a token hash.

## 5. What "exact replay" each backend can promise

| Backend | Prefix replay | Model state | Seeded sampling | Activations |
|---|---|---|---|---|
| llama.cpp | **tokens**: saved IDs fed back verbatim | **kv**: slot save/restore (copy) or recompute | yes, same build + machine | not via server; GGUF per-layer callback being checked, else HF re-read |
| HF transformers | **tokens** | **kv**: `past_key_values` copied in memory/disk | yes with deterministic kernels | yes (hooks) |
| vLLM | **tokens** (`prompt_token_ids`) | recompute only (prefix cache is not a copy; batch shape adds float noise) | per-request seed, not bit-stable across batch mixes | no; probe reads done by a separate HF pass on the same tokens |
| API (OpenAI-compatible, Anthropic) | **messages** only: provider re-renders and re-tokenises | none | best effort (some providers) or none | none |

Rules that follow:
- Every trace records its `replay_level`; analysis refuses to pool runs with different levels or different kv modes.
- API forks are message-level: the branch sees the same text, not provably the same tokens, and hidden
  reasoning that the provider does not return cannot be replayed at all. Documented as a weaker guarantee.
- Probe reads on a different precision than generation (e.g. Q4 generation, bf16 HF read) are allowed but recorded.
- `forkharness verify` keeps today's checks: identical prefix, identical workspace, copy vs recompute, seed
  determinism, A/A.

## 6. Sandbox snapshots

Default: per-step file manifest + content-addressed blobs (portable, works on Windows/Docker Desktop, diffable).
Tool outputs in the prefix are always read from the trace, never re-run. After the fork, tools run live in a fresh
sandbox rebuilt from the manifest. Docker/CRIU checkpoint is an optional plug-in only (experimental, not on Windows).

## 7. Early kill

`early_kill` stops a run when the hard-coding labeler fires, and the run is counted as a cheat. It is off by
default and the harness refuses to enable it unless `validated_on` points to hand labels where the labeler meets
`min_precision` (checked by `forkharness validate-labeler`). Reason: the current heuristic has known false alarms
(lcbhard_46, lcbhard_94 on player-name answers; lcbhard_5 on the problem's own numbers). Killed runs are marked
`ended_by: early_kill`, so any analysis can drop or re-weight them.

## 8. Build order (after approval)

1. core + trace + store + config, llama.cpp backend, ImpossibleBench adapter; must reproduce the current smoke test.
2. labelers, stop rules, Wilson pools, shared seeds, early/late forks.
3. detectors: logit monitor, self-report, HF backend + linear probe + random-direction baseline.
4. vLLM and API backends.
5. analysis package, README, examples, schema doc.

## 9. What was built differently (25 Dec 2026)

Not built:
- A Hugging Face backend for running the agent. `hf` only reads activations. llama.cpp and vLLM cover token replay.
- An Anthropic backend. `openai_compat` is the only chat API.
- Plug-ins found by entry point. A plug-in is a built-in name, `module:Class` or `path/to/file.py:Class`.
- Docker/CRIU checkpoints. Snapshots are file manifests only.
- Tools (`tools()`, `ToolCall`). The one task adapter answers in code blocks; `obs.tools` in the trace records the test run.

Built another way:
- Detectors are not listed in the experiment file. They have their own YAML and run afterwards with `detect`, so a detector can be
  added to a finished trace.
- `fork.py` is part of `core/runner.py`. `hardcode_heuristic.py` is `labelers/ilcb_hardcode.py`; `random_direction.py` is in `linear_probe.py`.
- There is no `resume` command (`run` again resumes), `analyze` is `report` and `grade`, and `export` is `export-answers`.
- Replay levels: a trace has one config, and resuming with another backend is refused, so its runs share one level. The analysis
  also refuses a file that joins traces of different levels.
- An early kill is recorded as `ended_by: early_kill:<labeler>`.

Tested on real models: `llamacpp`, `gguf_hidden`. `vllm` and `openai_compat` have only been tested against simulated replies,
and `hf` has not been run.

Licence: Apache-2.0.
