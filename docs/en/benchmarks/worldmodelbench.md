# WorldModelBench

**T2 World Generation & Prediction** · `worldmodelbench-t2v` · `worldmodelbench-i2v` · Text-to-video & first-frame image-to-video · Evaluates instruction following, commonsense, and physics adherence

Run all commands from the repository root. Complete the [common setup](README.md#common-setup) first. This page covers benchmark data, judge environment, and scoring weights. See [Generative Models](../generation.md#generative-models) for target model configuration.

## Overview

WorldModelBench provides 350 samples spanning 7 application domains and 56 subdomains. Both T2V and I2V share the same scenes, with each entry point generating 350 videos. VILA-EWM answers 8 questions per video, and scoring reads the official prompt templates from the pinned upstream `evaluation.py` placed under `$WORLDAAKIT_DATA/worldmodelbench/`. [Paper](https://arxiv.org/abs/2502.20694) · [Official code `00b7aa1`](https://github.com/WorldModelBench-Team/WorldModelBench/tree/00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf)

| Category | Questions / Video | Scoring Criteria |
|---|---:|---|
| Instruction Following | 1 | Whether objects and actions are accurate and achieve the goal described in the instruction (0–3 points) |
| Commonsense | 2 | Frame quality and temporal consistency (0 or 1 point each) |
| Physics Adherence | 5 | Newtonian motion, object deformation, fluid dynamics, object penetration, and gravity (0 or 1 point each) |

## Entry Points

| Benchmark ID | Endpoint | Protocol | Generator Input |
|---|---|---|---|
| `worldmodelbench-t2v` | `t2v` | `generation.text_to_video` | Concatenates `text_first_frame` and `text_instruction` with a space as the prompt |
| `worldmodelbench-i2v` | `i2v` | `generation.image_text_to_video` | First-frame image at `first_frame`, paired with `text_instruction` as the prompt |

Both entry points output a single video. The default judge is `vila-ewm-qwen2-1.5b` running in the `worldaakit-worldmodelbench` scoring environment. Both entry points have benchmark version `00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf+roles1`.

Common options live under `benchmark.options`.

| Option | Default | Description |
|---|---|---|
| `data` | `$WORLDAAKIT_DATA/worldmodelbench` | Shared data root directory for both entry points |
| `limit` | Full 350 samples per entry point | Take the first N items in manifest order (suite `--test` takes the first 8 per entry point) |

Judge environment, GPU, and checkpoint path options live under `benchmark.options.judge.options`. See [Environment](#environment) for environment setup and [Scoring Weights](#scoring-weights) for weight options.

## Data

Download the sample manifest and first-frame images from the [official dataset](https://huggingface.co/datasets/Efficient-Large-Model/worldmodelbench).

```bash
hf download Efficient-Large-Model/worldmodelbench --repo-type dataset \
  --include 'worldmodelbench.json' 'images/*' \
  --local-dir "$WORLDAAKIT_DATA/worldmodelbench"
curl -fsSL https://raw.githubusercontent.com/WorldModelBench-Team/WorldModelBench/00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf/evaluation.py \
  -o "$WORLDAAKIT_DATA/worldmodelbench/evaluation.py"
```

```text
worldaakit_data/worldmodelbench/
├── worldmodelbench.json    # 350 records with scene category, first-frame caption, instruction, and first_frame path
├── evaluation.py           # Pinned upstream evaluation.py (SHA-256 verified at scoring time for judge prompt templates)
└── images/                 # Preserve relative paths referenced by first_frame in the manifest
```

Both entry points validate the complete manifest and all 350 first-frame images before applying `limit`. Download `images/` even when running T2V only or a small subset.

## Environment

WorldModelBench scores generated videos using VILA-EWM. Installation requires Linux x86_64, Git, and Conda. The scoring node also requires an NVIDIA GPU with a CUDA 12.1-compatible driver.

Run the following commands from the repository root to create the isolated scoring environment `worldaakit-worldmodelbench`, pinned to [NVILA commit `36f6adc`](https://github.com/NVlabs/VILA/tree/36f6adcd11a10be1580caeb7e647e1b6f8517f89).

```bash
(
  set -e
  [[ -f pyproject.toml && -d src/worldaakit ]] || { echo "Please run from the WorldAAKit/ directory" >&2; exit 1; }
  conda create -y -n worldaakit-worldmodelbench python=3.10 pip
  judge_python() { conda run --no-capture-output -n worldaakit-worldmodelbench python "$@"; }
  vila() { judge_python -m pip "$@"; }
  vila install 'setuptools<70' wheel packaging numpy==1.26.4
  vila install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
  vila install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
  vila install --no-build-isolation deepspeed==0.9.5
  vila install -e 'git+https://github.com/NVlabs/VILA.git@36f6adcd11a10be1580caeb7e647e1b6f8517f89#egg=vila' \
    peft==0.13.2 'pyarrow<21' protobuf==3.20.3 -e .
  vila install triton==3.1.0
  judge_python -c 'import cv2, decord, flash_attn, worldaakit, llava; from llava.model.builder import load_pretrained_model; from pathlib import Path; assert (Path(llava.__file__).parent / "model/language_model/chat_templates/qwen2.jinja").is_file()'
)
```

The final command verifies that VILA imports cleanly and that the Qwen2 chat template is present. After downloading the [judge weights](#scoring-weights), run the [small-sample evaluation](#examples) on a GPU node to verify video scoring.

### Known `pip check` Notices

- Torch 2.3.0 declares a dependency on Triton 2.3.0. The scoring environment installs Triton 3.1.0 to supply `libdevice` required when importing VILA. See the [upstream VILA setup script](https://github.com/NVlabs/VILA/blob/36f6adcd11a10be1580caeb7e647e1b6f8517f89/environment_setup.sh).
- Under Python 3.10, `pip check` may report decord 0.6.0 as platform-incompatible due to a mismatch between its Linux wheel filename and internal metadata tag. See [decord #356](https://github.com/dmlc/decord/issues/356).

## Scoring Weights

T2V and I2V share a single VILA-EWM checkpoint. The default location for the judge `checkpoint` option is `$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b`.

```bash
hf download Efficient-Large-Model/vila-ewm-qwen2-1.5b \
  --local-dir "$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b"
```

Keep the full checkpoint directory intact. `--preflight` checks for `config.json` under `llm/`, `vision_tower/`, and `mm_projector/`.

## Examples

Example configs live in [`examples/worldmodelbench/`](../../../examples/worldmodelbench/). Relative paths inside YAML files resolve relative to the YAML file's directory.

| Config | Target Model | Scale | Output |
|---|---|---|---|
| [worldmodelbench_wan2.2-5b.yaml](../../../examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml) | Wan2.2-TI2V-5B (local GPU) | 350 T2V + 350 I2V | Three category scores and total score per entry point |
| [worldmodelbench-seedance.yaml](../../../examples/worldmodelbench/worldmodelbench-seedance.yaml) | [Seedance 2.5 API](../models/seedance25.md) | 350 T2V + 350 I2V | Same as above |

When using Wan, point `WAN22_ENV` to an environment with Wan Diffusers dependencies installed. When using Seedance 2.5, set `SEEDANCE_API_KEY` in `.env` (both entry points use the server's default video duration). Both configs score locally with VILA-EWM.

```bash
export WAN22_ENV=worldaakit-core GENERATION_GPUS=0
export WORLDMODELBENCH_ENV=worldaakit-worldmodelbench JUDGE_GPU=0
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
# CONFIG=examples/worldmodelbench/worldmodelbench-seedance.yaml   # Uncomment to use Seedance 2.5

worldaakit suite plan --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight   # First 8 per entry point, 16 total
worldaakit suite run --config "$CONFIG" --preflight          # 350 per entry point, 700 total
```

## Results

### Separating Inference and Scoring

Use the same config and identical sample selection. After running generation through `predict`, make the entire output suite run directory readable from the scoring node and point `--score-from` to that run directory.

```bash
worldaakit suite run --config "$CONFIG" --test --skip-score --preflight
# On the scoring node, set INFER_RUN to the run directory printed above
worldaakit suite run --config "$CONFIG" --test --score-from "$INFER_RUN" --preflight
```

Wan Diffusers prompt preprocessing relies on `ftfy`, installed via the project's `hf` extra in `WAN22_ENV`. VILA's `decord`, `llava`, and `flash_attn` live in `WORLDMODELBENCH_ENV`. If you use pre-existing environments, you may set either variable directly to the absolute path of its Python interpreter.

### Reading Scores

Each entry point writes its own `scorecard.json` and `result.json`. Under `metrics`, per-question scores are averaged across scored videos in that entry point before aggregation.

| Metric | Range | Calculation |
|---|---|---|
| `instruction_following` | 0–3 | Mean instruction-following score |
| `common_sense.total` | 0–2 | Sum of `common_sense.frame` and `common_sense.temporal` |
| `physics_adherence.total` | 0–5 | Sum of the five physics scores (`physics_adherence.` prefixed with `newton`, `deformation`, `fluid`, `penetration`, `gravity`) |
| `total` | 0–10 | `instruction_following + common_sense.total + physics_adherence.total` |
| `coverage` | 0–1 | Number of scored videos in the entry point divided by 350 |

For each run unit, `official/<Benchmark ID>/raw.json` records per-video judge responses (`preds`) and parsed scores (`accs`), while `summary.json` in the same directory stores the aggregated metrics for that entry point.
