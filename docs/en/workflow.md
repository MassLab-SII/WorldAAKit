# Evaluation Workflow

An evaluation starts with agreeing on a protocol: pick a model and benchmark, prepare data and runtime environments, confirm the plan, run, and interpret metrics alongside coverage.
This page brings single-pair runs, suites, subsets, resuming, and split-machine scoring into one workflow.

## 1. Choose a Pair

```bash
worldaakit catalog list
worldaakit catalog show --model wan2.2-ti2v-5b
worldaakit catalog show --benchmark worldmodelbench-i2v
```

Check each endpoint's protocol, input/output ports, and parameter schema. When multiple protocols match, specify `--protocol` explicitly.
See [Choosing Benchmarks](benchmarks.md) for task categories and [Catalog](catalog.md) for default checkpoint paths.

## 2. `plan`: Check What Will Execute

```bash
worldaakit plan --model mock --benchmark mock
worldaakit suite plan --config examples/mock/suite.yaml
```

| Status | Next Step |
|---|---|
| `runnable` | Proceed to checks or run |
| `needs_setup` | Inspect the dependency report and supply missing source code, environments, or assets |
| `not_applicable` | Switch endpoint, model, or benchmark according to the reported reason |
| `blocked` | Resolve missing judge configuration, unavailable protocols, or other explicit blockers |

`plan` inspects compatibility and prerequisites without installing dependencies or starting models, and may record planning evidence under the output root.

## 3. `setup` and `doctor`: Prepare and Verify

```bash
worldaakit suite setup --config my-suite.yaml --test
worldaakit suite doctor --config my-suite.yaml --test
```

`setup` prepares pinned sources, patches, locks, and creatable environments declared by plugin `Runtime` specs and checks assets, while `doctor` inspects readiness. Model weights and gated datasets must be obtained according to their own instructions and are not generically auto-downloaded by `setup`.
Target environments must be able to import the framework and adapters.

The three dependency groups can be prepared independently: `cases` requires sample data, `predict` requires the evaluated model, and `evaluate` requires scoring code and judges.
Accordingly, `--skip-score` does not require scoring dependencies, and `--score-from` does not require launching the evaluated model.

## 4. `run`: Small Subset First, Then Full

```bash
worldaakit suite run --config my-suite.yaml --test --preflight
worldaakit suite run --config my-suite.yaml --preflight
```

`--preflight` verifies all dependencies in the plan before execution, including cached stages. A normal `run` may skip preparing runtime environments for cached stages. Archived successful results do not necessarily still have their original environment available, so use `--preflight` depending on whether you want every environment checked.

Single-pair runs do not accept `--test`:

```bash
worldaakit run --model mock --benchmark mock --benchmark-option limit=1
```

Grouped tasks and simulation subsets follow domain-specific rules. VBench2's test mode preserves complete Diversity groups, while LIBERO scopes diagnostic runs via task and episode options. Interpret subset results as subsets. Full comparisons must preserve official grouping, repetitions, and aggregation.

## 5. Resume After Failure or Interruption

After fixing the issue, re-run the exact same command while keeping `output_dir`, model, cases, and result-affecting options unchanged.
The framework searches successful stage caches and resumes completed samples, API receipts, or simulation episode checkpoints at the granularity supported by each adapter.

| Situation | Resume Basis |
|---|---|
| Successful stage | Declared identity + artifact SHA-256 |
| Partially completed standard prediction | Recorded per-sample predictions |
| Accepted async API tasks | Persisted Operation / receipt |
| Stateless multi-turn models | Completed per-turn calls |
| Stateful multi-turn models | Completed episodes (unfinished sessions restart per protocol) |
| Official harnesses | Plugin-specific task/episode checkpoints and sampling state conventions |

A failed stage itself is never cached as successful. `--no-cache` forces recomputation and must not be used as a routine resume strategy for paid APIs.
For tasks with an "unknown submission outcome", consult the corresponding API guide first.

## 6. Split Generation and Scoring

```bash
worldaakit suite run --config my-suite.yaml --skip-score
worldaakit suite run --config my-suite.yaml --score-from /copied/generation-results
```

In the second step, all stages that invoke the evaluated model strictly reuse matching records and fail if any are missing.
Copying the complete run directory is sufficient for scoring. To resume unfinished API tasks on another machine, you must also transfer `.state/` from the output root.
See [Phased Evaluation](phased-evaluation.md) for step-by-step instructions.

## 7. Interpret and Archive Results

For a single pair, inspect `scorecard.json`, `result.json`, per-sample artifacts, and coverage. For a suite, also inspect per-cell statuses in `run.json`.
When one cell fails, the suite records that failure and continues running remaining pairs.
`not_applicable` cells remain in the summary without causing overall failure, whereas `blocked` or failed cells mark the overall run summary as failed.
For `suite plan`, inspect each cell's `status` (`runnable`, `needs_setup`, `blocked`, or `not_applicable`) in `run.json`.

When reporting results, retain model and benchmark versions, checkpoint versions, data splits, generation parameters, judge identities, coverage, task protocols, and seeds.
See [Outputs & Caching](results.md) for output layout and relocation rules, and [Troubleshooting](troubleshooting.md) for diagnosing errors.
