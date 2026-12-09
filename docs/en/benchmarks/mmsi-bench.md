# MMSI-Bench

**T1 Foundational World Understanding** · `mmsi-bench` · Multi-Image Spatial Reasoning

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

The model compares multiple viewpoints in the order specified by each question to infer cross-image object and spatial relationships. The 1,000 questions reference 2,550 image slots in total, spanning 1,987 distinct images. [Official Project](https://github.com/InternRobotics/MMSI-Bench) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/mmsi_bench/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `mmsi-bench` |
| Pinned versions | Dataset `ec7c92bfaf77`, upstream code `13e58a2b8b30` |
| Input protocol | `chat[image, interleaved, multi_image]` |
| Default split | `test`, 1,000 questions |
| Minimal sample | First multi-image question with all of its images |

`mmsi_score_protocol` defaults to `author_regex_v2`, with historical alternatives `legacy_author_regex_v1` and `nvidia_release_rule_v1`. `prompt_style: benchmark-v2` selects the benchmark prompt variant that instructs the model to enclose the option letter in backticks.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/RunsenXu/MMSI-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.mmsi_bench.data "$action"
done
```

The default root directory is `worldaakit_data/mmsi-bench/`. The preparation script exports ordered images and private answers from `MMSI_Bench.parquet`. Images are stored in `data/media/images/`, and questions and answers are stored in `data/manifests/`.

## Example

The [example YAML](../../../examples/mmsi-bench/cosmos3-edge.yaml) sets `limit: 1` to evaluate the first multi-image question along with all of its images. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/mmsi-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

`accuracy`, `by_question_type`, and `by_difficulty` all report multiple-choice accuracy (%). By default, answers are extracted using the authors' regular expressions, and `mmsi_llm_fallback_performed` in the results is `false`.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--mmsi-bench/result.json`. `scorecard.json` records per-stage status.
