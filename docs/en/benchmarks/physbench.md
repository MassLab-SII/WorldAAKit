# PhysBench

**T1 Foundational World Understanding** · `physbench` · Image & Video Physical Understanding

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

The public dataset covers object properties, object relationships, scenes, and dynamics. `physbench` joins public answers by original question ID and excludes 24 questions with anomalous labels. Some questions reference both images and videos. [Official Project](https://github.com/physical-superintelligence-lab/PhysBench) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/physbench/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `physbench` |
| Pinned versions | Dataset `478fd93da8ec`, upstream code `a7eadc4da554` |
| Input protocol | `chat[frame_labels, image, interleaved, multi_image, video]` |
| Default split | `full`, 9,978 questions (val 199, test 9,779) |
| Minimal sample | First valid question and all of its media |

`split` accepts `full`, `val`, or `test`.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/USC-PSI-Lab/PhysBench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.physbench.data "$action"
done
```

The default root directory is `worldaakit_data/physbench/`. `configs/curation_policy.json` records the exclusion rules, `data/source/answers.json` retains the official answers and groupings, and `data/manifests/full.*.jsonl` stores the questions and private labels.

## Example

The [example YAML](../../../examples/physbench/cosmos3-edge.yaml) sets `limit: 1` to evaluate the first valid question and all of its media. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/physbench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

The primary metric `metrics.official_accuracy` reports accuracy (%) under the official answer-extraction rules, while `official_domain_metrics`, `official_subtype_metrics`, `official_ability_metrics`, and `official_mode_metrics` provide grouped breakdowns. The denominator for the full curated public set is 9,978.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--physbench/result.json`. `scorecard.json` records per-stage status.
