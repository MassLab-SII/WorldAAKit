# CLI Reference

The installed command is `worldaakit`, equivalent to `python -m worldaakit`. This page documents the current options in [`cli.py`](../../src/worldaakit/cli.py). Run `--help` at any time to inspect your installed version.

## Command Overview

```text
worldaakit [--env-file PATH] COMMAND
  plan / setup / doctor / run       Single model × benchmark pair
  suite plan/setup/doctor/run       Combinations defined in YAML
  catalog list/show/matrix/docs     Discover, inspect, match, and generate catalog docs
  paths data/models                 Print effective local data or models root
  serve                             Serve a WorldAAKit model over HTTP
  new model/benchmark               Scaffold a new adapter
```

```bash
worldaakit --help
worldaakit run --help
worldaakit suite run --help
worldaakit serve --help
```

## Global Options

`--env-file PATH` specifies an environment file containing paths and secrets, placed before the subcommand. When omitted, only `.env` in the current directory is attempted, while an explicitly specified missing file raises an error. Existing shell environment variables take precedence.

```bash
worldaakit --env-file /secure/eval.env run --model mock --benchmark mock
```

## Single Pair: plan / setup / doctor / run

```bash
worldaakit plan --model mock --benchmark mock
worldaakit setup --model mock --benchmark mock
worldaakit doctor --model mock --benchmark mock
worldaakit run --model mock --benchmark mock
```

Shared options across all four commands:

| Option | Default | Description |
|---|---|---|
| `--model ID` | Required | Registered model ID |
| `--benchmark ID` | Required | Registered benchmark ID |
| `--protocol NAME` | Auto-match | Select a specific protocol when multiple protocols match |
| `--display-name NAME` | Model ID | Label identifying this checkpoint or configuration in results |
| `--output-dir DIR` | `outputs` | Output and history lookup root relative to the working directory |
| `--model-option KEY=VALUE` | Empty | Repeatable model option |
| `--benchmark-option KEY=VALUE` | Empty | Repeatable benchmark option |
| `--parameter KEY=VALUE` | Empty | Repeatable per-request generation/inference parameter |
| `--data-root DIR` | `WORLDAAKIT_DATA` or `./worldaakit_data` | Dataset root directory |
| `--models-root DIR` | `WORLDAAKIT_MODELS` or `./worldaakit_models` | Checkpoints root directory |
| `--skip-score` | Off | Run generation or rollout and skip final scoring |
| `--score-from DIR` | None | Reuse recorded predictions from `DIR` and score only |

`run` additionally accepts `--no-cache` (recompute all stages) and `--preflight` (check dependencies for the entire plan before running).
Single-pair commands do not accept `--test`. Use a benchmark's `limit` or track-specific subset options instead.

`plan` outputs compatibility, reasons, and stages. `setup` performs declared preparation steps, `doctor` inspects dependencies, and `run` executes the plan.
These commands may persist records under the output root.

## Suite: plan / setup / doctor / run

```bash
worldaakit suite plan --config examples/mock/suite.yaml --test
worldaakit suite setup --config examples/mock/suite.yaml --test
worldaakit suite doctor --config examples/mock/suite.yaml --test
worldaakit suite run --config examples/mock/suite.yaml --test --preflight
```

| Option | Description |
|---|---|
| `--config PATH` | Required suite YAML file |
| `--test` | Applies each benchmark's subset strategy, typically up to 8 samples |
| `--data-root DIR` / `--models-root DIR` | Override root directories specified in YAML |
| `--skip-score` / `--score-from DIR` | Phased execution and scoring |
| `--no-cache` | Disables historical cache reuse (`suite run` only) |
| `--preflight` | Checks all suite dependencies before running (`suite run` only) |

In suite mode, model options, request parameters, and output directories are defined in YAML—there are no CLI `--model-option`, `--parameter`, or `--output-dir` overrides. See [Suites & Configuration](configuration.md) for the full schema.

## Catalog

```bash
worldaakit catalog list --kind all
worldaakit catalog matrix
worldaakit catalog list --kind models --json
worldaakit catalog list --kind benchmarks --json
worldaakit catalog show --model wan2.2-ti2v-5b
worldaakit catalog show --benchmark vbench2
worldaakit catalog docs [--lang {en,zh,all}] [--output PATH]
```

`--kind` accepts `models`, `benchmarks`, or `all` (default `all`). `--json` outputs the catalog as JSON.
The catalog lists the protocols implemented by each model and accepted by each benchmark, and `catalog matrix` displays matching protocols for every pair. Multiple registered IDs belonging to the same WorldAA entry share the entry name and T-track tag (for example, both WorldModelBench T2V and I2V belong to T2). Framework extensions and self-checks report `null` as the official entry name.
`show` requires exactly one of `--model` or `--benchmark` and prints its spec, description, options, and source.
`docs` generates the catalog Markdown files (by default writing both `docs/en/catalog.md` and `docs/zh/catalog.md`; `--lang en|zh` selects one language and may be paired with `--output`).

## Serve

```bash
worldaakit serve --model mock --host 127.0.0.1 --port 8000
```

| Option | Default | Description |
|---|---|---|
| `--model ID` | Required | Model ID to serve |
| `--protocol NAME` | Auto-match | Protocol to serve when a model supports multiple protocols |
| `--model-option KEY=VALUE` | Empty | Repeatable server-side model option |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8000` | Listen port |
| `--output-dir` | `outputs` | Root directory for server jobs, files, and logs |
| `--api-key-env NAME` | None | Environment variable holding the bearer token (required when binding non-loopback addresses) |
| `--batch-size` | `8` | Maximum queued requests merged into a batch |
| `--data-root` / `--models-root` | Matching env vars | Server-side path root directories |

Clients still use the **original model ID** with `endpoint_url` set in model options. For service identity verification, HTTP endpoints, and stateful policy constraints, see [Remote Model Serving](serving.md).

## New

```bash
worldaakit new model my-model --protocol TEXT_TO_IMAGE
worldaakit new benchmark my-benchmark --protocol TEXT_TO_IMAGE --judge
worldaakit new model my-policy --harness
worldaakit new benchmark my-simulator --harness
```

In `new KIND ID`, `KIND` is `model` or `benchmark`. `--protocol` and `--harness` are mutually exclusive, and omitting both defaults to a `TEXT_TO_VIDEO` scaffold. `--judge` scaffolds a benchmark with its own scoring backend.
`--output PATH` targets a specific file or directory. Otherwise, the scaffold is written into the project's models/benchmarks entry directory.
Protocols defined in external plugin packages can be referenced as `--protocol my_package.contracts:MY_CONTRACT`.

## Exit Codes and Output Streams

| Exit Code | Meaning |
|---|---|
| `0` | Command succeeded according to its completion criteria |
| `1` | Execution/dependency failure, or single-pair plan is incompatible/blocked |
| `2` | Argument parsing error or CLI-caught exception |
| `130` | Interrupted by user |

Primary JSON output goes to stdout, while progress updates and diagnostics normally write to stderr. They can be redirected separately:

```bash
worldaakit run --model mock --benchmark mock > run-output.json 2> run-progress.log
```

A suite's `summary` reports total, applicable, and skipped cell counts. If no cells are applicable, `status` is `not_applicable` with exit code 1. When applicable cells exist, a successful `plan` indicates planning completed (check each cell for readiness). `run` additionally reports completed and failed counts, and any blocked or failed applicable cell causes the command to exit non-zero.
