# Quickstart: CPU-Only Evaluation

This tutorial uses the built-in `mock` model and benchmark to walk through sample loading, prediction, scoring, caching, and phased execution.
Complete [Installation](installation.md) first, and run all commands from the repository root.

## 1. Inspect What the Framework Discovers

```bash
worldaakit catalog list --kind models
worldaakit catalog show --model mock
worldaakit catalog show --benchmark mock
```

`catalog show` outputs JSON: `spec` describes the protocol and ports, `options` lists configurable options and defaults, `documentation` explains the adapter, and `source` shows where it was registered. The mock protocol is `demo.echo`: the model receives a `prompt` and returns the same `answer`, and the benchmark checks it against a private ground-truth answer using exact match.

## 2. Check and Run a Single Pair

```bash
worldaakit plan --model mock --benchmark mock
worldaakit doctor --model mock --benchmark mock
worldaakit run --model mock --benchmark mock --output-dir outputs/quickstart
```

The default dataset has two samples: `hello` and `world`. The JSON printed by the final command should include:

```json
{"success": true, "metrics": {"exact_match": 1.0}}
```

These are only the key fields from the output. `run_dir` is the timestamped run directory for this execution, where `scorecard.json` records stage statuses and metrics, `result.json` holds the evaluation result, `artifacts/` stores cases and predictions, and `evidence/` stores execution provenance.

## 3. Understand the Three Configuration Categories

Adding a prefix to the model alters its predictions and therefore its score:

```bash
worldaakit run --model mock --benchmark mock \
  --model-option 'prefix="answer:"' \
  --benchmark-option limit=1 \
  --output-dir outputs/quickstart-prefix
```

Now the model outputs `answer:hello` while the ground truth remains `hello`, giving `exact_match` of `0.0` (using a separate output directory prevents per-sample resume from reusing step 2's cached prediction).
Here, `prefix` is a **model option** and `limit` is a **benchmark option**. For real generative models, settings like `seed` and `steps` are **per-request parameters** passed via `--parameter`. `mock` does not define generative parameters.

## 4. Use Your Own Small Dataset

Create `my-samples.json` inside `WorldAAKit/`:

```json
[
  {"id": "one", "prompt": "open the door", "answer": "open the door"},
  {"id": "two", "prompt": "turn left", "answer": "turn left"}
]
```

Run:

```bash
worldaakit run --model mock --benchmark mock \
  --benchmark-option dataset=./my-samples.json \
  --output-dir outputs/my-mock
```

`prompt` is sent to the model, while `answer` stays on the benchmark side. Both correct predictions should yield `exact_match: 1.0`.
Sample IDs must be unique, and real tasks also validate input/output ports and artifact types.

## 5. Run a Suite

The repository includes a ready-to-run configuration:

```bash
worldaakit suite plan --config examples/mock/suite.yaml
worldaakit suite run --config examples/mock/suite.yaml
```

In this config, `dataset: ./mock_samples.json` is resolved relative to the **YAML file's directory**, and `output_dir: ../../outputs` resolves to `WorldAAKit/outputs/`. Each pair in a suite is called a cell. This example has one cell. The terminal prints the suite summary and each cell's actual run directory.

To debug on a small subset, use `worldaakit suite run --config examples/mock/suite.yaml --test`.
By default, `--test` caps each benchmark at up to 8 samples, though grouped tasks may keep larger complete groups.

## 6. Observe Caching

Re-run the `run` command from step 2 using the same `outputs/quickstart`. Each run creates a new timestamped directory, while identical stages can reuse previous successful records. Inspect the status and `cache` fields under `stages` in `scorecard.json`.
To force full recomputation:

```bash
worldaakit run --model mock --benchmark mock \
  --output-dir outputs/quickstart --no-cache
```

Changing `prefix` or the dataset produces a different identity, while changing the output root stops searching the old history by default.
See [Outputs, Caching & Interpreting Results](results.md) for exact rules.

## 7. Predict First, Score Later

```bash
worldaakit run --model mock --benchmark mock \
  --output-dir outputs/mock-generation --skip-score

worldaakit run --model mock --benchmark mock \
  --output-dir outputs/mock-scoring --score-from outputs/mock-generation
```

The first command only generates predictions without producing final scores. The second reuses those predictions and runs scoring, yielding `exact_match: 1.0`.
`--score-from` fails if it cannot find an exact match for the predictions. Model options, parameters, and cases must match on both sides.

Next, prepare a GPU and judge in [First Real Evaluation](first-evaluation.md), or read [Suites & Configuration](configuration.md) to turn single commands into evaluation matrices.
