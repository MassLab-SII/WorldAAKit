# VSI-Bench

**T1 Foundational World Understanding** · `vsi-bench` · Video Spatial Understanding & Numerical Estimation

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

The model watches indoor scene videos and answers questions on object counting, object size, distance, direction, appearance order, and route planning. Multiple-choice questions expect an option letter, while numerical questions expect a single number. [Official Project](https://github.com/vision-x-nyu/thinking-in-space) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/vsi_bench/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `vsi-bench` |
| Pinned versions | Dataset `bdcadb3fea44`, upstream code `51e089c3ae69` |
| Input protocol | `chat[frame_labels, interleaved, video]` |
| Default split | `full`, 288 scene videos, 5,130 questions |
| Minimal sample | First question and its scene video |

`split: debiased` selects 2,362 questions, and `split: pruned` selects 2,768 questions. The default `vsi_score_protocol` is `nvidia_source_10pt_le`, and alternatives include `official_code_11pt_le` (11 thresholds from the official code) and `paper_formula_10pt_lt`.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.vsi_bench.data "$action"
done
```

The default root directory is `worldaakit_data/vsi-bench/`. `data/media/videos/<dataset>/<scene>.mp4` stores the scene videos, and `data/manifests/full.*.jsonl` stores the full question set. The two subsets are filtered via the `pruned` field of the same manifest.

## Example

The [example YAML](../../../examples/vsi-bench/cosmos3-edge.yaml) sets `limit: 1` to evaluate the first question and its scene video. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/vsi-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

Multiple-choice questions are scored by letter match. Under the default source protocol, numerical questions are evaluated using mean relative accuracy over 10 thresholds from 0.50 to 0.95 (inclusive of boundaries), falling back to absolute error when the ground truth is 0. When all question types are present, directional difficulty levels are merged first and then aggregated into the 8-task macro average. When a subset does not cover all question types, read `per_type`.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--vsi-bench/result.json`. `scorecard.json` records per-stage status.
