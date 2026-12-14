# Phased Evaluation: Generate First, Score Later

Generation and scoring can run on separate machines: an API generation node needs no judge environment, and a GPU scoring node needs no API keys, generative models, or generation environments. Both phases use the exact same suite config and standard `run` / `suite run` commands with no separate handoff format: **the run directory itself is the handoff artifact**.

![Phased execution across generation and scoring nodes with stage identity](../../assets/worldaakit-pipeline.png)

## Commands

```bash
# Machine 1: run generation or rollout and skip final scoring (re-running resumes unfinished samples and accepted API tasks)
python -m worldaakit suite run --config suite.yaml --skip-score

# Copy the printed run directory (or the suite output_dir) to the scoring node, then run:
python -m worldaakit suite doctor --config suite.yaml --score-from ./generation-run
python -m worldaakit suite run    --config suite.yaml --score-from ./generation-run
```

The same works for a single pair: `worldaakit run --model ... --benchmark ... --skip-score`, followed by `--score-from DIR` when scoring. `plan`, `setup`, and `doctor` also accept both flags and check only the dependencies required by stages that will actually execute in that phase.

## Semantics

- `--skip-score` runs everything up to scoring (`cases → predict` for generation and T1 benchmarks, or closed-loop `rollout` for robotics) and skips final `evaluate`, printing the handoff directory and next `--score-from` command on completion.
- `--score-from DIR` reads sealed cases and predictions from the specified archive. Pass a single run directory to pin an exact run, or a parent directory to search for matching records underneath. The scoring stage can still reuse historical scores from the current output directory. All stages that invoke the evaluated model (`predict`, rollouts, native tasks) **strictly reuse and never execute**: if no record with an exact identity match exists, the stage fails and scoring is blocked—missing predictions are never silently generated. The model class is used solely for static `spec` and `classify`. It is never instantiated, set up, or launched.
- Reading from an explicit archive verifies provenance: adapter ID, options excluding runtime options, parameters, port bindings, and upstream artifact digests must all match, and artifact SHA-256 checksums must verify. Changing generation parameters or model options prevents matching old predictions.
- When `cases` options match the archive, `cases` is reused directly and the scoring node does not need raw data. Because adapter code versions are excluded from stage identity, pass `--score-from DIR --no-cache` after updating scoring code or scoring options so scoring re-runs against the archived predictions rather than reusing a prior score.
- `--score-from DIR --no-cache` re-runs scoring using the archived cases and predictions. When a parent directory contains multiple generation runs, valid cases and predictions are matched from the same run. Pass the exact run directory to lock the source.
- Requirements are computed per stage: `cases` checks dataset assets, `predict` requires only the model environment, and `evaluate` requires only the benchmark's scoring environment. Thus the generation node needs no judge installed, and the scoring node needs no generation environment.

## Files

Every run directory is self-contained: input files referenced by cases (such as first-frame images) and model outputs are stored content-addressed under `artifacts/objects/`, and stage records live in `evidence/stages/`. The entire directory can be copied or moved to other paths or machines, and absolute paths recorded inside are automatically relocated on reuse.

Paid API receipts are cross-run persistent state stored in `.state/` under the suite's `output_dir` (Seedance can alternatively specify `cache_dir`). Copying just the run directory is enough to hand off completed generations for scoring. To continue **unfinished** paid API tasks on another machine, move the entire `output_dir` together. Never transfer `.env`.

## Async APIs: Concurrency, Budgets, and Resume

Async models use model options to control execution. These are runtime options and changing them does not alter cache identity:

| Option | Default | Behavior |
|---|---:|---|
| `concurrency` | 1 | Number of samples handled concurrently, including polling and collection |
| `submit_interval_seconds` | Adapter default (generic 0, Seedance 5) | Minimum interval between new submissions |
| `max_new_tasks` | Unlimited | Cap on new tasks created in this run (`0` resumes existing tasks only) |

Within a single suite, multiple benchmarks targeting the same model ID and options share one new-task budget. Once the cap is reached, already accepted tasks still finish polling and collection. Submission intent is persisted before calling the API, and the Operation is saved afterward. Tasks with an unknown submission outcome are never automatically resubmitted.

A model controls per-sample failure handling through a single `classify(error, options=...)` method:

- `Excluded(code, message)`: Explicitly excluded (e.g., moderation refusal). `permanent=False` marks exclusions that can be reopened under different policy options (such as opt-in timeout skipping). Only exclusions with `allow_scoring=True` reduce the scoring denominator.
- `Deferred(message)`: Deferred to a later run and blocks scoring.
- `None`: Fatal error. Stops admitting new tasks while letting already accepted tasks complete.

Scoring uses only successful samples. `metadata.generation_coverage` in `result.json` records counts of selected, scored, refused, skipped, and incomplete-group samples along with per-sample reasons. If all samples are excluded, no score is produced. Benchmarks can implement `scoring_exclusions(cases, unavailable)` to mark successful samples that cannot be scored independently because siblings in their group are missing (such as complete groups in VBench2 Diversity).

For Seedance's resume policies (`retry_failed_samples`, `skip_timeouts`, `retry_unknown_submissions`, etc.), see [Seedance 2.5](models/seedance25.md#concurrency-rate-limiting-and-resume). Those policy options change prediction identity: after changing them, re-run `--skip-score`. Already accepted tasks resume from receipts without duplicate submission.
