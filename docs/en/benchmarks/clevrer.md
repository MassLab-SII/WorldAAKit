# CLEVRER

**T1 Foundational World Understanding** · `clevrer` · Physical Events and Causal Reasoning in Videos

Run the commands below from the `WorldAAKit/` root directory after completing [Common Setup](README.md#common-setup).

## Overview

The model watches synthetic videos of moving objects and answers four types of questions: descriptive, explanatory, predictive, and counterfactual. Descriptive questions require a short answer, whereas the other three require judging each candidate choice as `correct` or `wrong`. [Official Project](https://github.com/chuangg/CLEVRER) · [Data & Pinned Versions](../../../src/worldaakit/benchmarks/_backends/clevrer/resources.json)

## Entry Point

| Item | Configuration |
|---|---|
| Benchmark ID | `clevrer` |
| Pinned versions | Upstream code `98b842082ba4`, with question files verified by per-split SHA-256 |
| Input protocol | `chat[frame_labels, interleaved, video]` |
| Default split | `validation`, 5,000 scenes, 76,368 questions |
| Minimal sample | All questions for the first scene |

Sampling is performed at the scene level. `selection: canary` selects a fixed small subset (32 scenes, applicable only to the default validation split), and `split: train` uses the labeled training questions.

## Model and Environment

The `cosmos3-edge` example runs one replica per GPU on GPUs 0–7 in `worldaakit-core`. For a single GPU, set `gpus: [0]`. Download `nvidia/Cosmos3-Edge` and install the `hf` extra (Transformers ≥ 5.17.0) in the inference environment. [Weight Download & Transformers Compatibility Check](README.md#edge-base-weights)

## Data

The preparation script downloads the dataset at its pinned revision. [Official Release](https://clevrer.csail.mit.edu/)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.clevrer.data "$action"
done
```

The default root directory is `worldaakit_data/clevrer/`. `data/media/videos/validation/` stores the validation videos, and `data/manifests/validation.*.jsonl` stores the questions and answers. `download` fetches the question files and video archives for both `train` and `validation` (the videos are approximately 12.4 GB and 6.2 GB respectively, hosted on MIT servers). If interrupted mid-download, the script raises an error and deletes incomplete files—simply re-run the command. Both `prepare` and `validate` require the videos for both splits to be present, so a full download is still required even if you only intend to evaluate on `validation`.

## Example

The [example YAML](../../../examples/clevrer/cosmos3-edge.yaml) evaluates the full default split. Add `--test` to `suite run` for a small subset.

```bash
CONFIG=examples/clevrer/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## Results

Descriptive questions are scored by exact answer matching. The other three categories report both `per_option` and `per_question` accuracy, where a question counts as correct under `per_question` only if every option is judged correctly. `invalid_json_responses` counts multiple-choice responses that could not be parsed.

Inspect metrics in `outputs/<run_dir>/cells/<model_id>--clevrer/result.json`. `scorecard.json` records per-stage status.
