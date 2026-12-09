# EmbSpatial-Bench

**T1 Foundational World Understanding** · `embspatial-bench` · Embodied-Perspective Spatial Relation QA

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

Given a single indoor scene image and a question, the model determines the relative positions of objects. During data preparation, the authors' zero-based option indices are converted to answer letters while preserving the original option order for inference. [Official Project](https://github.com/mengfeidu/EmbSpatial-Bench) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/embspatial_bench/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `embspatial-bench` |
| Pinned versions | Dataset `e2733cacf0f2` |
| Input protocol | `chat[image, interleaved]` |
| Default split | `test`, 3,640 public evaluation questions |
| Minimal sample | First spatial relation question |

`choice_score_protocol` defaults to `explicit_final_choice_v2`. `sample_ratio` samples at the question level, with `sample_seed` defaulting to 2024.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/Phineas476/EmbSpatial-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.embspatial_bench.data "$action"
done
```

The default root directory is `worldaakit_data/embspatial-bench/`. `data/source/embspatial_bench.json` stores the official release, from which images are decoded into `data/media/images/`. `data/manifests/test.*.jsonl` stores the questions and separate ground-truth answers.

## Example

The [example YAML](../../../examples/embspatial-bench/cosmos3-edge.yaml) sets `limit: 1` to evaluate the first spatial relation question. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/embspatial-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

`accuracy` is the percentage of selected questions answered correctly. `by_relation` and `by_data_source` report both question counts and accuracy, allowing inspection of performance on the same spatial relation across different sources.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--embspatial-bench/result.json`. `scorecard.json` records per-stage status.
