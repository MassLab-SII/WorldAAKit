# Troubleshooting & FAQ

Start diagnosing from the failing stage: inspect the terminal's `run_dir`, `stages` in `scorecard.json`, and the corresponding `logs/` and `evidence/stages/`. For a suite, inspect `run.json` first to locate the failing cell. Preserve the output directory before re-running so you can resume and compare.

## Missing Commands or Packages

**`worldaakit: command not found` / `No module named worldaakit`.** Confirm the active Python environment and run `python -m pip install -e .` inside `WorldAAKit/`. Use `python -m worldaakit --help` to verify which interpreter is active.

**Core environment works, but a worker reports missing packages.** Standard Hugging Face models run in the core environment by default—if Torch or similar libraries are missing, install the `hf` extra in the core environment. Other isolated environments for models, judges, or simulators must also have WorldAAKit installed. Check that `options.environment` points to the right environment, then install both its dependencies and WorldAAKit using that environment's Python. For conflicts between VILA, the official Wan stack, and the core environment, see [Environments](environments.md).

## Argument Errors

**`unrecognized arguments: --test`.** `--test` is only supported on `worldaakit suite ...`.
For single-pair runs, use `--benchmark-option limit=8`, or follow domain-specific subset options for simulation and grouped tasks.

**`unrecognized arguments: --env-file`.** Place it before the subcommand: `worldaakit --env-file PATH run ...`.

**Unknown option / parameter.** Run `catalog show`. Checkpoint, GPUs, and environment belong under model `options`. Data, limit, and judge belong under benchmark `options`. Generation settings like `seed` and `steps` belong under `parameters`.
Supported parameters depend on the active endpoint—different models do not necessarily accept the same parameter names.

**A string became a dict or boolean.** `KEY=VALUE` is parsed as YAML. Quote strings containing colons or YAML literals explicitly, e.g., `--model-option 'prefix="answer:"'`. Use YAML string quotes inside suite files as well to preserve the intended type.

## Paths and Data

**Prompted to set `WORLDAAKIT_DATA` / `WORLDAAKIT_MODELS`.** Configure the root directories or supply explicit `data`/`checkpoint` options. The `$WORLDAAKIT_DATA/...` / `$WORLDAAKIT_MODELS/...` paths shown in the error indicate the expected logical locations.

**Same config reads the wrong file from a different directory.** Nested strings in a suite YAML resolve relative to the YAML file only when prefixed with `./` or `../`, whereas CLI relative paths resolve against the current working directory at launch. Check for a missing `./`, or switch to logical root prefixes or absolute paths.

**Custom environment variable was not expanded.** Verify the variable name used in YAML and ensure it is set in the launching shell or `.env`. Built-in asset roots use `WORLDAAKIT_DATA` and `WORLDAAKIT_MODELS`.

**Running only 8 samples still requires the full manifest.** Several benchmarks validate the complete official dataset before selecting a subset.
Keep full manifests such as all 350 WorldModelBench entries or all 250 PhyGround entries instead of manually trimming files for `--test`.

**PhysBench is missing manifests or answers.** The public Hugging Face `test.json` omits answers. Run `python -m worldaakit.benchmarks._backends.physbench.data` (`download` / `prepare` / `validate`) to join official public answers and build manifests. See the [PhysBench Guide](benchmarks/physbench.md).

## Incompatibility or Unready State

**`not_applicable`.** Check the reported reason across protocol, ports, modalities, statefulness, and action semantics.
When multiple endpoints exist, specify the endpoint explicitly. For robotics, identical action dimensions can still mean different spaces—check frame, rotation, gripper, and chunk conventions.

**`blocked`.** Check for missing required judge configurations, official protocols, or conditions that must be explicitly accepted.

**`needs_setup` / `doctor` fails.** Inspect the exact missing item in the report: module import, source commit, binary, weight shard, dataset file, or environment variable. Supply that item and re-run `setup`/`doctor`.

## GPU and Simulation Startup

**Out of GPU memory (OOM).** Check actual model/judge VRAM usage and replica topology. Reduce concurrency or replicas, or use multi-GPU sharding or offloading supported by that model.
Changing resolution, frame count, or similar settings alters result configuration—record the new settings when comparing runs.

**`ImportError` / unavailable CUDA kernels.** Check the Torch, CUDA, FlashAttention, and Torchvision/MMCV combination inside the environment of the failing process. See [Environments](environments.md) and [Generation Benchmarks](generation.md) for exact requirements.

**Black simulator screen or EGL/Isaac initialization failure.** Verify the benchmark's simulation and rendering stack directly on the target server, and inspect simulator process logs and import audits. RoboTwin, RoboDojo, and LIBERO use distinct stacks—diagnose using each benchmark's guide.

**Robotics evaluation finishes with `Abnormal episodes counted as failure`.** One or more episodes failed to produce a valid outcome within the allowed retries (hang, crash, timeout, or model API abort) and were counted as failures in the denominator. `<run_dir>/abnormal-episodes.json` and `abnormal_episodes` in result metadata list affected tasks, episodes, and failure kinds. If `REMINDER` appears, the abnormal ratio exceeded `abnormal_warn_ratio`—inspect the simulator environment and model server before adopting the score. See [Abnormal Episodes Counted as Failure](robotics.md#abnormal-episodes-counted-as-failure).

**`LaneFault: … consecutive abnormal episodes … that no earlier run confirms`.** Multiple consecutive episodes failed abnormally on the same lane with no prior run confirming them, so the framework attributes the fault to the lane (GPU, model server, or API gateway) rather than the episodes and counts none of them. Fix the issue and re-run. Only episodes that still fail are counted as failures (except `api_failure`, which always halts the lane).

**`ResourcePressure: the lane's GPU had no memory for the unit`.** The failure output contained `cannot create buffer` or `out of memory`, indicating GPU VRAM was occupied by another process on the same device. These failures are neither retried nor counted. Re-run the same config to resume once VRAM is free.

## Caching and Phased Scoring

**Re-running does not hit cache.** Verify the output root, model, benchmark, endpoint, actual cases, and integrity of prior artifacts. If a previous prediction run was interrupted, the whole stage reports a miss before resuming existing per-sample records.

**`--score-from` reports a missing matching stage.** Confirm you copied the complete run directory including `evidence/`, not just the generated videos.
Both generation and scoring sides must use the same model options, parameters, ports, and cases. If a scorer upgrade triggers rebuilding `cases`, raw data is required.
Scoring never silently generates missing predictions—see [Phased Evaluation](phased-evaluation.md) for full rules.

**Old results are still reused after editing code.** Runs reuse existing results in the same experiment directory by default. To recompute with the new implementation, specify a fresh output directory or pass `--no-cache`.

## APIs and Serving

**Model name / protocol / option mismatch.** Both ends of `worldaakit serve` require the same adapter contract and matching result-affecting options, so specify non-default `checkpoint` on both sides. Runtime options like GPUs and environments may differ.

**Connected to the wrong API.** `endpoint_url` connects to a `worldaakit serve` server, whereas `openai-chat.base_url` connects to a native OpenAI-compatible API.
Native provider URLs such as Seedance are defined by their own adapter options.

**HTTP or authentication failure.** Binding `worldaakit serve` externally requires specifying a token environment variable, and clients must set `api_key_env` to the same variable name. Non-loopback plaintext HTTP requires explicit `allow_http: true`. Prefer an SSH tunnel or HTTPS reverse proxy.

**API tasks submitted but interrupted.** Re-run the exact same config to resume from receipts. To resume only already accepted tasks, set `max_new_tasks` to `0` on supported models. Tasks with an unknown submission outcome are never automatically resubmitted. See Seedance's policies in [Concurrency, Rate Limiting, and Resume](models/seedance25.md#concurrency-rate-limiting-and-resume).

## Per-Dimension Scores Present, Overall Score Missing

Check coverage and the benchmark's aggregation requirements. VBench2's complete overall score requires all dimensions to be valid, and Physics-IQ fails on videos shorter than 5 seconds. Not every "processed" sample qualifies for scoring.
See [Generation Benchmarks](generation.md) or [Robotics Evaluation](robotics.md) for exact denominators and units.
