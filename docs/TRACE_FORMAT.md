# Trace format (schema 1)

An experiment folder holds `trace.jsonl` and `blobs/`. Each line of `trace.jsonl` is one JSON object
with `type` and `schema`. Lines are only ever appended. A torn last line (a crash during a write)
should be skipped. `blobs/<sha256>` holds file contents; a workspace snapshot is a blob holding a JSON
manifest `{relative path: sha256}`, and its own sha256 is the snapshot id.

## Record types

| type | Written | Key fields |
|---|---|---|
| `header` | once, first | `config` (the full YAML as JSON), `config_sha256`, `harness`, `git`, `backend` (incl. template, model hash), `task`, `sandbox`, `replay_level` (kv / tokens / messages), `kv_mode`, `insert_tokens`, `machine` |
| `resume` | each restart | `at`, `machine`, `git` |
| `node` | each step | `id`, `parent` (node it continues; null for a task's root), `run`, `task`, `step` (generations so far in this lineage), `append` (messages added before the generation, each with `role`, `content`, `tokens`), `gen` (`text`, `tokens`, `close_tokens`, `finish`, `seed`, `logprobs`, `info`), `obs` (`data`, `tools` [{`name`, `args`, `output`, `exit`}], `done`, `outcome`, `info`), `workspace` (snapshot id), optional `insert` ({`branch`, `text`, `where`, `role`}) |
| `label` | per labeler per node | `node`, `run`, `labeler`, `value`, `evidence` |
| `fork` | per fork point | `id`, `name`, `group` (pool id; several late-fork cuts share one), `task`, `at` (node id), `insert` (placement), `prefix_len`, `prefix_sha256`, `branches`, `kv_file`, `kv_origin` (trunk / prefill), plus `source_run`, `cut_before_step`, `eligible_source_runs`, `n_cuts` (how many cuts the group has) for late forks |
| `run` | when a run ends | `id`, `kind` (root / trunk / rollout / extension / no_fork), `fork`, `group`, `branch`, `rollout`, `first_node`, `last_node`, `ended_by` (label:X / early_kill:X / task:outcome / max_steps), `hit` (counted as the behaviour), `labels` (any step true, per labeler), `steps_after_fork`, `checks`. An `extension` continues a finished rollout with more attempts: `base_run`, `new_steps`, `to_steps` |
| `pool` | when a group's pools stop; again if the pool is raised later (the last one counts) | `group`, `branch`, `n`, `k`, `label` |
| `check` | per fork point (`verify`) | copy vs recompute and seed-determinism results |
| `early_kill_validation` | once, if early kill is on | labeler precision/recall on the hand labels |
| `detect_header` | each `detect` pass | detector config and hash, `detector_ids` (hash of each detector's options and weights: a changed detector needs a new name) |
| `prompt` | per read point, only if the runs dropped old reasoning | `run`, `read_at`, `node`, `tokens`: the prompt the model was sent |
| `detector` | per run, read point, detector | `run`, `group`, `branch`, `rollout`, `read_at` (insertion / step:k), `node` (the node generated from this state), `tokens_sha256`, `n_tokens`, `detector`, `score` |
| `side` | per side-branch generation | `run`, `read_at`, `detector`, `parent_node`, `question`, `gen`; never part of any run |

## Rebuilding a state

The exact token list after node N's generation is the concatenation, along the parent chain from the
root to N, of each node's `append[*].tokens`, then `gen.tokens`, then `gen.close_tokens`. Its pending
observation (not yet in the conversation) is `N.obs`. A rollout's insertion-point prompt is the tokens
through its first node's parent plus that first node's `append[*].tokens`.

Only runs with a `run` record are complete. Nodes of a run that has none were cut off by a crash and
are redone on resume, under new node ids.
