# VLABench Non-Interactive Skill Sequences

**T1 Foundational World Understanding** · `vlabench-static`

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

Given the original scene image, a numbered mask image, and a language instruction, the model outputs a `skill_sequence` containing skill names and parameters, which is scored by how closely the predicted sequence matches the reference annotation. Six dimensions cover common sense, complex tasks, math & technology, physical laws, semantics, and spatial understanding. [Official Project](https://github.com/OpenMOSS/VLABench) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/vlabench_static/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `vlabench-static` |
| Pinned versions | Dataset `b432f0c69ec0`, upstream code `cf588fe60c0c` |
| Input protocol | `chat[image, interleaved, multi_image]` |
| Default release | `vlm_evaluation_v1.0`, 6 dimensions, 4,500 episodes |
| Minimal sample | Original image, numbered image, and instruction for the first episode |

The `scoring_protocol` option defaults to `vlabench-four-metrics-string-entity-ids-v2`. Specify `upstream-v1` for historical scoring.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/VLABench/vlm_evaluation_v1.0)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.vlabench_static.data "$action"
done
```

The default root directory is `worldaakit_data/vlabench-static/`. Keep `dataset/vlm_evaluation_v1.0/<dimension>/<task>/<sample>/`. Each sample contains `input/input.png`, `input/input_mask.png`, `input/instruction.txt`, and the private reference `output/operation_sequence.json`. Loading verifies that all 4,500 episodes are present.

## Example

The [example YAML](../../../examples/vlabench-static/cosmos3-edge.yaml) sets `limit: 1` to evaluate the original image, numbered image, and instruction of the first episode. Remove `limit` to run the full default release above.

```bash
CONFIG=examples/vlabench-static/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

The scorer uses NetworkX to compare skill dependency graphs. `total_score` combines skill match (40%), entity match (40%), joint skill-and-entity match (10%), and exact match (10%). Invalid plans score 0. Results report each sub-metric and per-dimension score, plus `dimension_macro` when all six dimensions are covered.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--vlabench-static/result.json`. `scorecard.json` records per-stage status.
