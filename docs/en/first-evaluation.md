# First Real Evaluation: Cosmos 3 Edge × CV-Bench

This tutorial connects the local multimodal model `cosmos3-edge` to `cv-bench`, evaluating visual multiple-choice questions through the unified `chat` protocol. Start with `--test` to verify inference and scoring on a small subset, then run all 2,638 questions.

## 1. Prepare Data, Checkpoints, and Environment

The example launches workers in the Conda environment `worldaakit-core` with the `hf` extra and `transformers>=5.17.0` (see the [Installation Guide](installation.md#local-hugging-face-models) and [Edge Base Weights](benchmarks/README.md#edge-base-weights)). You need an NVIDIA GPU and sufficient storage for the model snapshot and dataset.

```bash
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
worldaakit catalog show --model cosmos3-edge
worldaakit catalog show --benchmark cv-bench
```

Default layout:

```text
$WORLDAAKIT_DATA/cv-bench/
$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge/
```

Follow the [CV-Bench handbook](benchmarks/cv-bench.md) to download the official dataset and `nvidia/Cosmos3-Edge` weights. If stored elsewhere, set `checkpoint` or `data` explicitly in the config.

## 2. Choose the Example Suite

The [CV-Bench example](../../examples/cv-bench/cosmos3-edge.yaml) uses the `cosmos3-edge` chat endpoint with `benchmark-v2` prompts. It sets `environment: worldaakit-core`, `gpus: [0, 1, 2, 3, 4, 5, 6, 7]` and `gpus_per_worker: 1`. Each GPU processes a different subset of questions. For a single GPU, set `gpus: [0]` and keep the environment setting. See the [Configuration Guide](configuration.md).

## 3. Check Compatibility and Dependencies

```bash
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
worldaakit suite setup --config examples/cv-bench/cosmos3-edge.yaml
worldaakit suite doctor --config examples/cv-bench/cosmos3-edge.yaml
```

`suite plan` displays the status, reason, and run directory for each pair. `plan.json` inside that directory records endpoint bindings and stages.
`doctor` checks declared dependencies including the model environment, dataset, and weights. `needs_setup` means additional preparation is required—resolve the exact paths or import errors shown in the report before running.

## 4. Complete a Small-Subset Run

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight --test
```

Once complete, inspect the suite run directory printed to the terminal:

```text
outputs/
└── cv-bench-cosmos3-edge-test-<timestamp>/
    ├── run.json
    └── cells/cosmos3-edge--cv-bench/
        ├── scorecard.json
        ├── result.json
        ├── artifacts/
        └── evidence/
```

In `result.json`, inspect `accuracy`, per-sample records, and coverage.

## 5. Run Full Evaluation or Split Across Machines

Omit `--test` to run all 2,638 questions. The full evaluation reports the weighted accuracy in `metrics.official_combined_accuracy`.

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

When reusing the same output directory, previously completed samples are reused by case ID and remaining samples are generated; use a new output directory for an independent full run.
If prediction and scoring run on separate machines:

```bash
# Prediction machine
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --skip-score

# After copying the prediction run directory to the scoring machine, pass the transferred path:
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml \
  --score-from /transferred/cv-bench-cosmos3-edge
```

Keep model, parameter, and case settings identical. Changing only GPUs, environments, or logical root paths still allows reuse.
See [Phased Evaluation](phased-evaluation.md) for handoff artifacts and matching rules.

## 6. Swap in Your Own Model

If your model already exposes a compatible `chat` endpoint in the [Catalog](catalog.md) (such as `cosmos3-edge` or `hy-embodied-vlm-1.0-a3b`), simply swap `model.id` and the corresponding model options.
For hosted foundation model APIs or local vLLM/SGLang servers, use the generic `openai-chat` entry and distinguish models with `base_url`, `model`, and `display_name`.
For standard local Transformers vision-language checkpoints whose size or name is not registered separately, use the generic `hf-chat` entry and distinguish checkpoints with `checkpoint` and `display_name`.
If a model requires custom loading or inference logic, start with [Adding a Model](adding-a-model.md) to implement `CHAT`.

To evaluate video generation models, pick `worldmodelbench-i2v`, `worldmodelbench-t2v`, `phyground`, or `vbench2` and prepare their judge environments.
Required environment variables for complete examples are listed in the [Examples Index](../../examples/README.md), and scoring protocols are detailed in [Generation Benchmarks](generation.md).
