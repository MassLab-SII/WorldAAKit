# Suites & Configuration

A suite is a YAML file describing models, benchmarks, input roots, and an output directory.
It is loaded by `load_suite()` and expanded into individual evaluation pairs. Full CLI and YAML examples are shown below.

## Where the Three Value Types Go

| Category | CLI | YAML | Typical Values |
|---|---|---|---|
| Model options | `--model-option KEY=VALUE` | `model.options` | checkpoint, environment, GPUs, API URL |
| Benchmark options | `--benchmark-option KEY=VALUE` | `benchmark.options` | data, split, limit, judge, tasks |
| Per-request parameters | `--parameter KEY=VALUE` | `model.parameters` | seed, steps, fps, temperature |

Options accepted by each adapter are declared via `Option`. Unknown options are rejected, and per-request parameters are validated against the endpoint's schema.
Run `worldaakit catalog show --model ID` / `--benchmark ID` to inspect actual configurable options, and check the endpoint's `parameters` for generation parameters.

```bash
worldaakit run --model wan2.2-ti2v-5b \
  --benchmark worldmodelbench-i2v \
  --model-option gpus='[0,1]' \
  --benchmark-option limit=8 \
  --parameter seed=42 --parameter frames=121 --parameter fps=24
```

CLI `KEY=VALUE` values are parsed as YAML: `42` is an integer, `true` is a boolean, `[0,1]` is a list, and `null` is null.
When a value contains shell-special characters or must remain a string, wrap it in single quotes for the shell and YAML quotes inside—for example, `--model-option 'prefix="answer:"'`.

## Matrix Form: `models` × `benchmarks`

```yaml
name: video-comparison
output_dir: ./outputs/video-comparison
data_root: /data/worldaakit
models_root: /models

models:
  - id: wan2.2-ti2v-5b
    options:
      gpus: [0]
    parameters:
      seed: 42
      frames: 121
      fps: 24
  - id: wan2.2-ti2v-5b-official
    options:
      checkpoint: $WORLDAAKIT_MODELS/Wan-AI/Wan2.2-TI2V-5B
      environment: worldaakit-wan
      gpus: [0]
    parameters:
      seed: 42

benchmarks:
  - id: worldmodelbench-i2v
  - id: phyground
```

`wan2.2-ti2v-5b` uses the default core environment `worldaakit-core`, while the official backend conflicts with core dependencies and uses `worldaakit-wan` instead.
Two models × two benchmarks produce four cells. A suite runs cells sequentially, while concurrency is controlled by each adapter's model replicas, async driver, or simulation lanes. Incompatible pairs remain in the report marked `not_applicable` rather than forcing input/output conversions.

## Explicit Form: `runs`

Use `runs` when different pairs need distinct parameters, judges, or paths:

```yaml
name: paired-runs
output_dir: ./outputs/paired-runs
runs:
  - model:
      id: wan2.2-ti2v-5b
      options: {gpus: [0]}
      parameters: {seed: 42, frames: 121, fps: 24}
    benchmark:
      id: worldmodelbench-i2v
      options: {limit: 8}
  - model:
      id: mock
    benchmark:
      id: mock
```

Each suite uses one form: either `runs` or a `models` × `benchmarks` matrix. Declaring both forms, using unknown keys, or duplicating keys raises an error.
Put options under `model.options`, `model.parameters`, or `benchmark.options`. When one side of an existing `runs` entry uses a string ID, flat sibling fields are still accepted for that side (e.g., `model: mock` with `model_options: {prefix: X}`). Once that side is expanded into a mapping, move its fields inside the mapping as well.

## Top-Level Fields

| Field | Default | Meaning |
|---|---|---|
| `name` | YAML filename stem | Suite name and run directory prefix |
| `output_dir` | `outputs` next to the YAML file | Root directory for historical results, cache lookup, and persistent state |
| `data_root` | `WORLDAAKIT_DATA` or `./worldaakit_data` | Root directory for `$WORLDAAKIT_DATA` |
| `models_root` | `WORLDAAKIT_MODELS` or `./worldaakit_models` | Root directory for `$WORLDAAKIT_MODELS` |
| `models`, `benchmarks` | Empty | Matrix axes (must produce at least one pair) |
| `runs` | Empty | Explicit list of pairs |

`--test` is enabled via the CLI, and the loader does not treat `test_mode: true` inside YAML as an activation switch.
CLI `--data-root` and `--models-root` override the corresponding suite fields and are forwarded to worker processes.

## Paths and Variable Expansion

When launched from the project root, default data and checkpoint directories are `./worldaakit_data` and `./worldaakit_models`. Both the CLI and data preparation commands load `.env` from the current working directory, and the CLI also supports `worldaakit --env-file /path/to/.env …`. Existing shell environment variables take precedence. Root paths in `.env` may be absolute or relative to the `.env` file's directory:

```dotenv
WORLDAAKIT_DATA=./worldaakit_data
WORLDAAKIT_MODELS=/mnt/shared/checkpoints
```

`.env` is a plain key-value file. `$(pwd)` is not executed, while `${PWD}`, if present, references the launching process's working directory. To express "next to this `.env` file", write `./` directly. In the shell, inspect effective absolute paths with `worldaakit paths data` and `worldaakit paths models`, or pass the same path to `hf download` via `export WORLDAAKIT_MODELS="$(worldaakit paths models)"`.

Root precedence is CLI > explicit suite root > shell > `.env` > default directory under the current working directory. `$WORLDAAKIT_DATA` and `$WORLDAAKIT_MODELS` also serve as prefixes for plugin default paths, resolving to the final roots chosen for the run. Legacy `$DATA` and `$MODELS` in older YAML files remain supported. To point to a specific asset, override that adapter's `data` or `checkpoint` option directly.

| Syntax | Interpretation |
|---|---|
| `output_dir: ./outputs/demo` | Relative to the suite YAML directory |
| `options: {checkpoint: ../weights/model}` | Nested strings starting with `./` or `../` resolve relative to the suite YAML directory |
| `data_root: /mnt/data` | Absolute path |
| `checkpoint: $WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge` | Resolved against the models root when the adapter uses the path |
| `environment: ${MODEL_ENV}` | Expanded from environment variables when loading the suite |
| `environment: ${MODEL_ENV:-abc}` | Falls back to `abc` when the variable is unset or empty |

Bare relative paths in nested options such as `weights/model` are not automatically resolved relative to the suite file. Prefix with `./weights/model` when you want suite-relative resolution.
Relative paths in `output_dir`, `data_root`, and `models_root` always resolve relative to the suite file.
An undefined `${NAME}` does not become a valid path automatically—set required variables before running examples.
`${NAME:-default}` supports plain string defaults.

Relationship between root directories and explicit paths: explicit `checkpoint` / `data` options take precedence over an adapter's default path, while default `$WORLDAAKIT_DATA/...` / `$WORLDAAKIT_MODELS/...` paths are resolved from the roots only when not explicitly overridden. See [Catalog](catalog.md) for the default path table.

Each suite determines its own data root and models root when creating its runner. A single Python process can execute suites with different roots, and each suite's workers inherit its own settings.

## Parameter Precedence

```text
Explicit user parameters > Model endpoint default parameters > Benchmark suggestions in Case.parameters
```

For example, if a benchmark suggests `seed=42` and the model defaults to `seed=0`, omitting `seed` uses the model default `0`, whereas specifying `parameters: {seed: 109}` uses `109`. A closed schema filters out benchmark suggestions that the model does not support, whereas an unknown parameter explicitly provided by the user raises an error.

Frame count, resolution, and sampling settings affect evaluation protocols and outcomes—record them in your config and keep them when comparing results.

## Configuring Judges and Checkpoints

Judges are loaded by the benchmark. For example, WorldModelBench uses `vila-ewm-qwen2-1.5b` by default, and you can configure its environment, GPUs, and checkpoint under the benchmark's `options.judge`.

```yaml
name: worldmodelbench
models:
  - id: wan2.2-ti2v-5b
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options:
          checkpoint: $WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b
          environment: worldaakit-worldmodelbench
          gpus: [1]
```

Multiple benchmarks sharing a judge setup can reference the same YAML anchor. The judge's checkpoint and scoring parameters are recorded in evaluation provenance, allowing the generation phase to run independently on another machine.

To evaluate two checkpoints of the same model, set `model.options.checkpoint` and `model.display_name` for each entry. Set `model.protocol` (e.g., `robot.robodojo.joint`) only when multiple protocols match simultaneously.

## GPUs, Replicas, and Concurrency

The T1 Cosmos 3 Edge examples set `environment: worldaakit-core` to launch isolated workers. With `gpus: [0, 1, 2, 3, 4, 5, 6, 7]` and `gpus_per_worker: 1`, each worker loads a full model and receives a different subset of requests. Use `gpus: [0]` for a single GPU. If you omit `environment` for this chat endpoint, Transformers runs in the main process with `device_map="auto"`. In that mode, set `CUDA_VISIBLE_DEVICES` before starting the process to restrict its GPUs.

| Option | Where to Set | Effect |
|---|---|---|
| `gpus: [0, 1, 2, 3]` | Model or judge `options` | Explicitly assigns available GPU indices |
| `gpus_per_worker: 2` | Model or judge `options` | Uses 2 GPUs per replica for generic isolated models (4 GPUs yield 2 replicas) |
| `concurrency` | Async model or supporting judge `options` | Number of in-flight requests (exact semantics and defaults depend on the adapter) |
| `gpus`, `per_gpu`, or `lanes` | Interactive benchmark `options` | Allocates simulation lanes across episodes |
| `max_new_tasks` | Async model `options` | Budget for newly submitted tasks (`0` resumes known tasks only) |

Parallelism strategy depends on the adapter: FSDP, Ulysses, tensor parallelism, or native servers are declared by each model. Check each integration's guide and `catalog show` for supported multi-GPU options.

## Options and Cache Scope

Each option declares a scope that determines which stage identities include it (checked strictly during `--score-from DIR` archive replay and `worldaakit serve` handshakes):

| Scope | Typical Options | Stage Identity Covered |
|---|---|---|
| Model `predict` | Checkpoint, output-affecting settings | `predict` (and downstream `evaluate` identity) |
| Benchmark `cases` | Data, split, limit | `cases` (and downstream stages) |
| Benchmark `evaluate` | Scoring settings | `evaluate` only |
| `runtime` | GPUs, environment, concurrency, server URL | Excluded from stage identity |

Standard runs treat `output_dir` as an experiment boundary and reuse existing completed stages and per-sample predictions within the same `output_dir` by default. To evaluate a modified checkpoint, generation setting, or scoring setup without reusing prior outputs, specify a fresh `output_dir` or pass `--no-cache` (use `--score-from DIR --no-cache` to rescore archived predictions). Omitting an option versus explicitly writing its default value may also produce different strict identities—keep configs written consistently when expecting `--score-from` matches. See [Outputs & Caching](results.md).
