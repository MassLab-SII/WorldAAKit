# PIO

**T1 Foundational World Understanding** · `pio` · S1/S2 Affordance / Manipulation Region Grounding

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

Given an image and a natural-language instruction, the model localizes a single target bounding box. S1/S2 uses 214 distinct images in total. The model submits one bounding box as its grounding prediction (submitting only a point counts as an invalid box), while annotated polygons are retained exclusively by the scorer to compute reference bounding boxes. S3 requires predicting action trajectories and belongs to T4, so the current `pio` entry point runs S1/S2 only. [Official Project](https://github.com/xavihart/PIO) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/pio/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `pio` |
| Pinned versions | Upstream code `d66274a8c8a9` |
| Input protocol | `chat[image, interleaved]` |
| Default split | `all`, 500 S1/S2 grounding questions |
| Minimal sample | One target bounding box on the first task image |

`split` accepts `all`, `s1` (229 questions), or `s2` (271 questions). `bbox_output_space` defaults to `per_axis_1000`, with the origin at the top-left corner and each axis normalized to 0–1000, prompting the model to output `[{"bbox_2d":[x1,y1,x2,y2]}]`. Other options are `normalized` (prompting `[x1,y1,x2,y2]` in the 0–1 range) and `pixels` (parsing responses in pixel coordinates while keeping the 0–1 prompt format, intended solely for models that natively output pixel boxes).

## Model and Environment

The example uses the local QA model `cosmos3-edge`, which requires a CUDA GPU. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the Python environment running the evaluation. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://github.com/xavihart/PIO)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.pio.data "$action"
done
```

The default root directory is `worldaakit_data/pio/`. The preparation script downloads `s1s2.json` and `images_s1s2/` from the authors' repository and reconstructs `data/media/images/` and `data/manifests/`.

## Example

The [example YAML](../../../examples/pio/cosmos3-edge.yaml) sets `limit: 1` to evaluate one target bounding box on the first task image. Remove `limit` to run the full default split above.

```bash
CONFIG=examples/pio/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

`mean_iou_normalized` is the mean normalized IoU across all samples. During scoring, predicted boxes are converted to pixel coordinates and compared against the enclosing bounding box of the ground-truth polygon with `human_error=0`. Invalid boxes receive a score of 0 and are counted in `invalid_predictions`. The `score` field under `by_stage` and `by_subclass` is the mean multiplied by 100.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--pio/result.json`. `scorecard.json` records per-stage status.
