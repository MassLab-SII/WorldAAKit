# Outputs, Caching & Interpreting Results

## Finding Run Outputs

A single `worldaakit run` prints `run_dir` in its terminal JSON, creating a new timestamped directory each time.
A suite's output layout is shown below (each cell's exact path is also recorded in `cells[].run_dir` in the suite summary):

```text
<output_dir>/
├── .setup/                         # plan / setup / doctor records
├── .state/                         # cross-run persistent state: API receipts, judge calls, episodes, etc.
└── <suite-name>-<timestamp>/
    ├── run.json                    # suite run summary
    └── cells/<model>--<benchmark>/
        ├── scorecard.json
        ├── result.json             # written after evaluate completes
        ├── plan.json
        ├── artifacts/
        │   ├── cases.jsonl
        │   ├── predictions.jsonl
        │   ├── index.jsonl
        │   └── objects/            # content-addressed inputs/outputs preserving file extensions
        ├── evidence/
        │   ├── provenance.json
        │   ├── events.jsonl
        │   ├── cache-index.json
        │   ├── stages/
        │   └── setup/
        └── logs/
```

Not every stage produces every file: stopping after `predict` does not write a final `result.json`.
Individual adapters may also keep native outputs in their own working directories.

## Check Status Before Scores

| File / Field | Question It Answers |
|---|---|
| `cells` in suite `run.json` | Which pairs succeeded, failed, were `not_applicable`, or were `blocked`? |
| `scorecard.success` | Did every stage in this plan succeed? |
| `scorecard.stopped_after` | Did the run intentionally stop at an intermediate stage? |
| `scorecard.stages` | Which stages executed, hit cache, or failed? |
| `scorecard.cases` / `predictions` | How many cases and predictions were recorded? |
| `result.metrics` | Which metrics did the benchmark return? |
| `result.samples` / `metadata` | What are the per-sample judgments, protocol, judge, coverage, and diagnostics? |

Under `--skip-score`, `success: true` means generation completed cleanly (scoring has not run yet). Check `scorecard.json` and `result.json` for final stage status and valid sample counts.

Each benchmark defines its own metrics, and the framework does not compute a cross-benchmark composite score. For instance, WorldModelBench's `total` is on a 0–10 scale, Physics-IQ Verified and Original use different scoring formulas, and robotics success rates must be read alongside task and episode coverage.

## Coverage and Comparability

When summarizing by WorldAA tasks, retain each model's exact version, sub-protocol, native metrics, and denominators item by item. Mark missing evaluations as missing, and record `0` only when the actual evaluated score is zero. Task views, capability views, and benchmark views may reference the same underlying scores, so display metrics with different units separately. For example, report WorldModelBench T2V and I2V separately, and report VLABench non-interactive skill-sequence scores separately from closed-loop robotics success rates. When claiming downstream gains from a world model, also provide baselines matched in data, training, and control budgets.

Generative APIs may explicitly refuse certain samples. Exclusions permitted to narrow the scoring denominator are recorded in `result.metadata.generation_coverage`, including counts and reasons for selected, scored, refused, skipped, and incomplete-group samples.
If all samples are excluded, no score is reported.

Alongside scores, always record: selected subset, actually scored samples, complete groups, dataset version, model and judge versions, generation settings, and seeds.
Label `--test`, moderation-filtered subsets, and full official protocol results separately. Robotics guides also report `protocol_complete`, `official_comparable`, or diagnostic flags.

## How Results Are Reused Inside an Experiment Directory

A standard run treats `output_dir` as an experiment boundary. When resuming the same model, benchmark, and endpoint, valid saved predictions are reused by sample ID and only missing samples are generated. For example, if sample A is already generated and you later edit A's prompt while adding B, resuming keeps A's existing prediction and generates only B. To compare modified prompts, assign a new `output_dir` for the new experiment. Renaming only the suite name still resumes from the existing output directory.

When a complete score already exists and its scoring inputs remain reusable, the framework reuses the existing score as well. Expanding from `--test` to a full run fills in the missing predictions and scores the full sample set.

Interrupted generation can resume from persisted samples and API receipts. Keep previous run directories and `.state/`. In `scorecard.json`, `cache.source_run` records the source run for full-stage cache hits. To regenerate or rescore under new settings, use a fresh output directory or pass `--no-cache` explicitly. Recomputing paid API calls may incur additional charges.

## Relocation and Archiving

**Scoring only or archiving completed results:** Copy the entire run directory, including `artifacts` and `evidence`. Referenced input files and generated outputs are stored in content-addressed storage and automatically relocated when reading history. On the scoring node, point `--score-from` to that run directory or a parent directory containing it.

**Continuing unfinished API or simulation runs:** Keep the output root directory along with `.state/`, and migrate any custom `cache_dir` used by specific models.
Completed stage handoffs and persistent state for unfinished tasks serve different roles—see [Phased Evaluation](phased-evaluation.md).
