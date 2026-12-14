# CV-Bench

**T1 Foundational World Understanding** · `cv-bench` · 2D & 3D Visual Understanding from Images

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

The 2D subset evaluates counting and spatial relationships across two sources: ADE20K and COCO. The 3D subset uses Omni3D images to evaluate depth and distance. The model receives an image, question stem, and choices, and outputs an option letter. [Official Project](https://github.com/cambrian-mllm/cambrian) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/cv_bench/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `cv-bench` |
| Pinned versions | Dataset `bc284db50d03` |
| Input protocol | `chat[image, interleaved]` |
| Default split | `test`, 2,638 questions (2D 1,438, 3D 1,200) |
| Minimal sample | First image multiple-choice question |

`split` accepts `test`, `2D`, or `3D`. `choice_score_protocol` defaults to `explicit_final_choice_v2`, which extracts the option letter from the final response.

## Model and Environment

The `cosmos3-edge` example runs one replica per GPU on GPUs 0–7 in `worldaakit-core`. For a single GPU, set `gpus: [0]`. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the inference environment. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/nyu-visionx/CV-Bench)

```bash
python -m worldaakit.benchmarks._backends.cv_bench.data download
```

The default root directory is `worldaakit_data/cv-bench/`. `download/test_2d.parquet` and `download/test_3d.parquet` can be used directly as inputs. The first run materializes images only for the selected questions. Directories that already contain `configs/benchmark.json` automatically use the manifest.

## Example

The [example YAML](../../../examples/cv-bench/cosmos3-edge.yaml) uses `prompt_style: benchmark-v2` for all 2,638 test questions. Add `--test` to `suite run` for a small subset.

```bash
CONFIG=examples/cv-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

`accuracy` is the accuracy (%) across all selected questions, with grouped metrics reported by `type`, `task`, and `source`. When all three sources have samples, `official_combined_accuracy` is computed as `(ADE20K + COCO) / 4 + Omni3D / 2`.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--cv-bench/result.json`. `scorecard.json` records per-stage status.
