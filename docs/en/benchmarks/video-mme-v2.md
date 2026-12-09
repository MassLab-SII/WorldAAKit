# Video-MME-v2

**T1 Foundational World Understanding** · `video-mme-v2` · Grouped Video Understanding

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

Each video is paired with four related multiple-choice questions. Beyond per-question accuracy, official scoring also evaluates whether answers within the same clip are consistent and whether reasoning across questions is coherent. [Official Project](https://github.com/MME-Benchmarks/Video-MME-v2) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/video_mme_v2/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `video-mme-v2` |
| Pinned versions | Dataset `31ca5db7bc5c`, upstream code `28fc3bcfbd4d` |
| Input protocol | `chat[frame_labels, interleaved, video]` |
| Default split | `test`, 800 videos, 3,200 questions |
| Minimal sample | First video and its 4 questions |

Sampling is performed at the video level. `selection` accepts `full`, `canary`, or `pilot`, where the latter two are fixed subsets.

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://huggingface.co/datasets/MME-Benchmarks/Video-MME-v2)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.video_mme_v2.data "$action"
done
```

The default root directory is `worldaakit_data/video-mme-v2/`. Keep `data/source/test.parquet`, which the scorer uses to reconstruct the four-question group structure. Videos are stored in `data/media/videos/`, and each record links to its image sequence via video ID.

## Example

The [example YAML](../../../examples/video-mme-v2/cosmos3-edge.yaml) sets `limit: 1` to evaluate the first video and its 4 questions. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/video-mme-v2/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

`metrics.official_primary.avg_acc` is the per-question accuracy (%), `metrics.official_primary.non_lin` aggregates the official nonlinear score over complete four-question groups, and `metrics.official_primary.consistency` and `metrics.official_primary.coherence` correspond to relevance groups and logic groups respectively (`metrics.official_primary.sensitivity.*` reports sensitivity analyses and is not a primary score). When a four-question group is incomplete, only per-question accuracy `metrics.question_accuracy` is reported.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--video-mme-v2/result.json`. `scorecard.json` records per-stage status.
