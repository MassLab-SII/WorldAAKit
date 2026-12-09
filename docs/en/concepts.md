# Core Concepts

WorldAAKit connects evaluated models and benchmarks through a named contract (`Protocol`). A model declares the calls it can fulfill, and a benchmark declares the calls it requires for evaluation. Both sides can be developed independently while referencing the same definition.

![Architecture of WorldAAKit](../../assets/worldaakit-architecture.png)

| Concept | What It Determines | Example |
|---|---|---|
| Model ID | Architecture and implementation of the system under test (checkpoints are passed via options) | `pi05` with `checkpoint` |
| Benchmark ID | Dataset, tasks, environment, protocol, and scoring rules | `robodojo` |
| Protocol | Inputs, guaranteed outputs, and execution semantics of a single call | `robot.robodojo.joint` |
| Local Endpoint | Entry point and parameters used by an adapter to implement a protocol | Seedance's `i2v` implementing `generation.image_text_to_video` |

## Binding and Compatibility

The planner compares full protocol names and required capability flags, while prefixes are used purely for grouping. Chat protocols take ordered messages and return an assistant message by default, with flags (`image`, `video`, `multi_image`, `interleaved`, `frame_labels`, `multi_turn`, `tools`, `usage`) specifying optional capabilities. Camera-conditioned video generation uses the dedicated `generation.camera_to_video` protocol, where passing camera control inputs alongside the initial frame is mandatory.

Robotics protocols fix the environment, observations, actions, and execution semantics. RoboDojo's `joint` and `eef` protocols execute bimanual joint and end-effector targets respectively, while tool-calling VLMs participate via `chat` using the pinned RoboProbe scaffold. Similarly, LIBERO accepts `robot.libero.osc_pose` (7-DoF OSC chunks), `robot.libero.osc_pose_joints` (with arm joint angles), and multi-image `chat` models via the built-in measured-feedback scaffold, with all routes sharing the same tasks and episode scoring.

`worldaakit catalog matrix` lists compatible models and protocols for every benchmark. Unique matches bind automatically. When multiple protocols match, choose one via `--protocol`. Matching is independent of checkpoint training history, and `plan` separately reports whether the current configuration, data, and environments are ready. Judges belong to scoring implementations, and generation servers can run standalone up to `predict`.

## Data Contracts

`Case` holds model inputs and private `targets`. `Request` carries only the current model inputs, expected outputs, and generation parameters. `ArtifactBundle` records sample-aligned outputs and provenance. Standard offline benchmarks score bundles directly, whereas interactive benchmarks execute environments using the bound unified model handle and pass episodes and related artifacts to their evaluator.

## Execution Plan

Standard evaluations compile into three stages (`cases → predict → evaluate`), with stage identity governing reuse across machines and runs:

![WorldAAKit staged execution pipeline and stage identity](../../assets/worldaakit-pipeline.png)

- `cases` validates unique sample IDs and port types, copying referenced input files into the run directory.
- `predict` receives only `Case.inputs`, with parameters merged in precedence order **explicit user value > model default > `Case.parameters` suggestion**. Closed parameter schemas filter unsupported benchmark suggestions, whereas explicitly passed unknown or invalid parameters always raise an error.
- `evaluate` verifies coverage first, then hands private targets and predictions to the benchmark.

When a benchmark implements `turns()` or `rollout()`, the middle stage becomes `benchmark.rollout`: episodes run on lanes (pinned to GPUs via `lanes`), stateless endpoints resume turn-by-turn, and stateful endpoints reuse whole episodes. Official harness `HarnessBenchmark` implementations are also `rollout()` stages running one task batch per episode. Judges spin up on demand during evaluation and shut down when the stage ends. All execution modes share dependency checks, retries, timeouts, caching, and evidence tracking.

## Caching Rules

Standard runs automatically reuse existing results for the same model, benchmark, and endpoint within the same experiment directory. On interruption, completed samples and receipts for accepted async tasks enable resume. Pass `--no-cache` to force recomputation, or choose a fresh `output_dir` for isolated controlled comparisons. See [Outputs, Caching & Results](results.md).

## Outputs

Every `run` creates a timestamped run directory (for suites: `<output_dir>/<name>-<timestamp>/cells/<model>--<benchmark>/`):

```text
scorecard.json   result.json   plan.json
artifacts/   cases.jsonl  predictions.jsonl  index.jsonl  objects/   # Content-addressed, preserves extensions
evidence/    provenance.json  events.jsonl  stages/*.json  setup/*.json  cache-index.json
logs/        Per-process stdout/stderr and progress events
```

Run directories are self-contained and relocatable, and paths recorded inside are automatically rebased upon reuse. Cross-run persistent state (paid API receipts, simulation episode checkpoints) lives under `<output_dir>/.state/`, while `plan`/`setup`/`doctor` records live under `<output_dir>/.setup/`.
Scores from different benchmarks are interpreted independently, and the framework never computes cross-benchmark composite scores.

## Environments and Setup

An adapter uses a `Runtime` declaration (`runtime.py`) to specify where its code executes and what that environment requires:

| Field | Purpose |
|---|---|
| `environment`, `environment_file` | Default conda environment name, overridden by the user via the `environment` option (conda name, env directory, or interpreter path). `environment_file` lets `setup` create missing conda environments |
| `imports`, `checks` | Modules that must be importable and Python snippets that must pass in the target interpreter |
| `sources`, `python_paths`, `import_roots` | Commit-pinned source repos (automatically fetched and verified by `setup`), injected `PYTHONPATH` entries, and required module import origins |
| `assets`, `binaries`, `secrets`, `requires` | Required files or directories, executables on `PATH`, environment variables, and conditions requiring explicit user acceptance |
| `launcher`, `gpus`, `gpus_per_replica`, `shard`, `fail_fast`, `isolate` | Isolated execution topology (`isolate=False` prepares the environment solely for `context.call`/`command`) |

Placeholders `{name}` reference path options and `{source:name}` references a fetched source checkout. The framework compiles `Runtime` into `setup` requirements (`core` / `conda` / `venv` / `git`) and an isolated execution plan. `requirements_for_run()` and `execution` are derived from it and must not be overridden. Requirements are scoped per stage: `cases` validates its own data, `predict` requires only the model environment, and `evaluate` requires only the benchmark scoring environment. `setup` prepares and locks dependencies, `doctor` only inspects, and `run` prepares environments only for stages that actually execute (cache-hit stages need no environment). The worker entry point is `python -m worldaakit._engine.worker`, requiring Python ≥3.10 with WorldAAKit and the adapter importable.

`Runtime(isolate=False)` keeps the adapter inside the core process while invoking official programs in an isolated environment via `context.command()`, without installing WorldAAKit there and supporting Python 3.9. `context.call()` still uses the framework worker. See [Isolated Environments for Official Harnesses](adding-a-benchmark.md#isolated-environments-for-official-harnesses).

## Progress Reporting

Call `context.report_progress(completed, total, description=..., unit=...)` inside execution methods with cumulative counts. Parallel shards use distinct `source` values. External processes append JSONL lines to the file specified by the `WORLDAAKIT_PROGRESS_FILE` environment variable:

```json
{"completed": 12, "total": 350, "description": "Scoring", "unit": "samples"}
```

The terminal refreshes in place interactively and prints periodic updates when redirected. When `total` is unreported, only active status is displayed without fabricating percentages. Events are logged in `evidence/progress/<stage>.jsonl`.
