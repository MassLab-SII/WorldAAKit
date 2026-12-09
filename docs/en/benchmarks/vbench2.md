# VBench 2.0

**T2 World Generation & Prediction** · `vbench2` · Text-to-video · 18 dimensions across 5 categories evaluating intrinsic faithfulness

Run all commands from the repository root. Complete the [common setup](README.md#common-setup) first. This page covers benchmark data, scoring environment, and judge weights only. See the corresponding model documentation for target model environments.

## Overview

VBench 2.0 ([paper](https://arxiv.org/abs/2503.21755) ·
[official code `fd18b3d`](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/VBench-2.0))
covers 18 dimensions with 1,230 English prompts. Each dimension runs its own official scorer, including video VLMs, LLMs, tracking, optical flow, and detection models.
The official scoring code is vendored in `benchmarks/_backends/vbench2/_vendor/`, pinned to the revision above.

| Category | Dimensions (Prompt Count) |
|---|---|
| Human Fidelity | Human_Anatomy (120) · Human_Identity (46) · Human_Clothes (75) |
| Creativity | Diversity (10) · Composition (53) |
| Controllability | Dynamic_Spatial_Relationship (69) · Dynamic_Attribute (91) · Motion_Order_Understanding (99) · Human_Interaction (100) · Complex_Landscape (30) · Complex_Plot (60) · Camera_Motion (108) |
| Commonsense | Motion_Rationality (58) · Instance_Preservation (57) |
| Physics | Mechanics (57) · Thermotics (50) · Material (50) · Multi-View_Consistency (97) |

Each category score is the mean of its constituent dimensions, and `Total_Score` is the mean of the five category scores (0–1), matching the [official leaderboard](https://huggingface.co/spaces/Vchitect/VBench_Leaderboard/blob/e9dbab668a7adba693b8ff6964787ea2124fff3f/app.py#L678).

## Entry Points

| Field | Value |
|---|---|
| Benchmark ID | `vbench2` |
| Protocol | `generation.text_to_video`: takes `prompt` and outputs a video |
| Scoring Environment | Isolated Conda environment `worldaakit-vbench2`, configured via `environment` (see [Environment](#environment)) |
| Version | `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490-all-v5` |

Common options:

| Option | Default | Description |
|---|---|---|
| `environment` | `vbench2` | Scoring environment: Conda environment name, environment directory, or interpreter path |
| `gpu` | `0` | Scoring GPU(s), e.g., `0,1,2,3` (each GPU runs one scoring shard) |
| `limit` | Full dataset | Take the first N prompts in official order, sampling round-robin across dimensions |
| `test_mode` | `false` | Take the first prompt from each dimension, covering all 18 dimensions (37 videos total). Automatically enabled by `--test` |
| `prompt_variant` | `raw` | Official raw English `prompt_en`. Augmented prompts are used only when explicitly set to `vbench2_aug` or `wanx_aug` |
| `samples_per_prompt` | `1` | Videos generated per prompt for standard dimensions (Seedance 2.5 uses `1`, and local model examples use `3`) |
| `diversity_samples_per_prompt` | `20` | Videos generated per prompt for Diversity (minimum 2) |
| `seed` | `42` | Base seed (seeds for multiple samples are deterministically derived from it) |
| `data` | `$WORLDAAKIT_DATA/vbench2` | Data root directory |

See [Scoring Weights](#scoring-weights) for judge checkpoint path options, and [Built-in Catalog & Paths](../catalog.md#default-data-and-weight-locations) for the full option list.

## Data

Download the evaluation annotations and the full `prompts/` directory from the official repository in one step, including English/Chinese prompts, two sets of augmented prompts, and per-dimension annotations.

```bash
VBENCH_DATA="$WORLDAAKIT_DATA/vbench2"
VBENCH_SRC=$(mktemp -d)
git -C "$VBENCH_SRC" init -q
git -C "$VBENCH_SRC" remote add origin https://github.com/Vchitect/VBench.git
git -C "$VBENCH_SRC" sparse-checkout set --no-cone '/VBench-2.0/prompts/' '/VBench-2.0/vbench2/VBench2_full_info.json'
git -C "$VBENCH_SRC" fetch --depth 1 --filter=blob:none origin fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
git -C "$VBENCH_SRC" checkout --detach FETCH_HEAD
mkdir -p "$VBENCH_DATA"
cp -R "$VBENCH_SRC/VBench-2.0/prompts" "$VBENCH_SRC/VBench-2.0/vbench2/VBench2_full_info.json" "$VBENCH_DATA/"
```

```text
worldaakit_data/vbench2/
├── VBench2_full_info.json
└── prompts/
```

## Environment

All 18 VBench 2.0 dimensions share a single scoring environment. Run the following commands from the WorldAAKit root directory. On Linux x86_64, PyTorch, Torchvision, FlashAttention, and MMCV all install from prebuilt CUDA packages.

```bash
CONDA_OVERRIDE_CUDA=12.6 conda create -y -n worldaakit-vbench2 --override-channels -c conda-forge \
  python=3.10 pip 'ffmpeg=*=gpl*' numpy=1.26 pytorch-gpu=2.5.1 torchvision=0.20.1 \
  'mmcv=2.2.0=cuda120*' flash-attn=2.7.2
conda activate worldaakit-vbench2
python -m pip install uv

uv pip install -e . 'torch==2.5.1' 'torchvision==0.20.1' 'numpy==1.26.4' 'setuptools<81' wheel \
  transformers==4.51.0 peft==0.15.2 qwen-vl-utils==0.0.8 sentencepiece protobuf==3.20.3 \
  mmengine==0.10.7 mmdet==3.0.0 mmyolo==0.6.0 lvis==0.5.3 timm==0.4.12 \
  albumentations==1.4.19 opencv-python-headless==4.10.0.84 scenedetect==0.6.5.2 \
  decord imageio easydict yacs termcolor einops shortuuid gdown==5.2.0 \
  'llava @ https://github.com/LLaVA-VL/LLaVA-NeXT/archive/79ef45a6d8b89b92d7a8525f077c3a3a9894a87d.zip' \
  'ms-swift @ https://github.com/Vchitect/VBench/archive/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490.zip#subdirectory=VBench-2.0/vbench2/third_party/Instance_detector'
uv pip install --no-deps retinaface-pytorch==0.0.8 \
  'cotracker @ https://github.com/facebookresearch/co-tracker/archive/82e02e8029753ad4ef13cf06be7f4fc5facdda4d.zip'
uv pip install --no-deps --no-build-isolation \
  'yolo-world @ https://github.com/AILab-CVC/YOLO-World/archive/4826695a84ce370dad7fe4cb555a6c7162f3751d.zip'

# Relax the MMCV upper-bound check in detection packages per upstream VBench2 instructions.
sed -i "s/^mmcv_maximum_version = '2.1.0'/mmcv_maximum_version = '2.3.0'/" \
  "$CONDA_PREFIX"/lib/python3.10/site-packages/{mmdet,mmyolo}/__init__.py
# Restrict LLaVA's optional Llama 3 template registration to the local tokenizer cache.
sed -i 's/return AutoTokenizer.from_pretrained(tokenizer_id)$/return AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)/' \
  "$CONDA_PREFIX/lib/python3.10/site-packages/llava/conversation.py"
conda deactivate
```

`CONDA_OVERRIDE_CUDA=12.6` lets Conda resolve CUDA builds even on CPU-only install nodes. A compatible NVIDIA driver is required on the scoring node.

Once the local assets listed below are in place, scoring runs fully offline.

Specify this environment in your suite configuration so the framework invokes it in an isolated worker during scoring:

```yaml
benchmark:
  id: vbench2
  options:
    environment: ${VBENCH2_ENV:-worldaakit-vbench2}
    gpu: ${JUDGE_GPU:-0}
```

`worldaakit suite doctor` and `--preflight` verify the following inside the scoring environment without downloading missing files:

- CUDA and imports of LLaVA, Swift, and CoTracker v2
- `lvis==0.5.3` and LVIS metadata
- MMCV/Torchvision NMS operators
- FFmpeg `libx264` encoding support
- All scoring modules and checkpoint files

## Scoring Weights

All weights live under `$WORLDAAKIT_MODELS`. The default locations in the table below map one-to-one to their options. If you follow this layout, no explicit paths are needed in your configuration.

| Dimension | Asset | Option | Default Location (under `$WORLDAAKIT_MODELS/`) |
|---|---|---|---|
| 12 content & reasoning dimensions¹ | LLaVA-Video-7B-Qwen2 | `judge` | `lmms-lab/LLaVA-Video-7B-Qwen2` |
| Same as above | SigLIP | `vision_tower` | `google/siglip-so400m-patch14-384` |
| Complex_Plot, Complex_Landscape, Human_Interaction, Motion_Order_Understanding | Qwen2.5-7B-Instruct | `qwen` | `Qwen/Qwen2.5-7B-Instruct` |
| Camera_Motion, Multi-View_Consistency | CoTracker2 | `cotracker_checkpoint` | `facebook/cotracker/cotracker2.pth` |
| Multi-View_Consistency | RAFT things | `raft_checkpoint` | `VBench2/raft_model/models/raft-things.pth` |
| Human_Identity | ArcFace | `arcface_checkpoint` | `Vchitect/VBench-2.0_models/Human_Identity/resnet18_110.pth` |
| Human_Identity | RetinaFace | `retinaface_checkpoint` | `VBench2/retinaface/retinaface_resnet50.pth` |
| Human_Anatomy | CLIP | `clip` | `openai/clip-vit-base-patch32` |
| Human_Anatomy | YOLO-World XL | `yolo_checkpoint` | `Vchitect/VBench-2.0_models/Human_Anatomy/YOLO-World/yolo_world_v2_xl_obj365v1_goldg_cc3mlite_pretrain-5daf1395.pth` |
| Human_Anatomy | Human/face/hand anomaly detectors | `anatomy_{human,face,hand}_checkpoint` | `Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/{human,face,hand}.pth` |
| Human_Anatomy | LVIS annotations & class texts | `anatomy_data_root` | `VBench2/YOLO-World/data` |
| Instance_Preservation | Official instance anomaly LoRA | `instance_adapter` | `VBench2/instance_anomaly_detector/model` |
| Instance_Preservation | Qwen2.5-VL-3B-Instruct base | `instance_model_root` | `Qwen/Qwen2.5-VL-3B-Instruct` (relative to `$WORLDAAKIT_MODELS`) |
| Diversity | VGG19 | `vgg19_checkpoint` | `VBench2/vgg19-dcbb9e9d.pth` |

¹ Human_Clothes, Composition, Dynamic_Spatial_Relationship, Dynamic_Attribute, Motion_Rationality, Mechanics, Thermotics, Material, plus the 4 dimensions in the Qwen row.

Preflight validates assets for all 18 benchmark dimensions. Even if `limit` selects only a subset of dimensions, all assets in the table above must be present.

Hugging Face assets:

```bash
for repo in lmms-lab/LLaVA-Video-7B-Qwen2 google/siglip-so400m-patch14-384 \
            Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-VL-3B-Instruct openai/clip-vit-base-patch32; do
  hf download "$repo" --local-dir "$WORLDAAKIT_MODELS/$repo"
done

hf download facebook/cotracker --include cotracker2.pth \
  --local-dir "$WORLDAAKIT_MODELS/facebook/cotracker"

hf download Vchitect/VBench-2.0_models \
  --include 'Human_Anatomy/anomaly_detector/*' 'Human_Anatomy/YOLO-World/*xl*.pth' 'Human_Identity/*' \
  --local-dir "$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models"
```

Download the remaining weights and LVIS annotations from their official release URLs. The Instance LoRA uses `gdown` from the scoring environment.

```bash
V="$WORLDAAKIT_MODELS/VBench2"
mkdir -p "$V/raft_model" "$V/retinaface" "$V/YOLO-World"

# Diversity: VGG19
curl -fL --retry 3 https://download.pytorch.org/models/vgg19-dcbb9e9d.pth -o "$V/vgg19-dcbb9e9d.pth"

# Multi-View_Consistency: RAFT things
curl -fL --retry 3 https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip -o "$V/raft_model/models.zip"
unzip -o "$V/raft_model/models.zip" 'models/raft-things.pth' -d "$V/raft_model" && rm "$V/raft_model/models.zip"

# Human_Identity: RetinaFace ResNet50
curl -fL --retry 3 \
  https://github.com/ternaus/retinaface/releases/download/0.01/retinaface_resnet50_2020-07-20-f168fae3c.zip \
  -o "$V/retinaface/model.zip"
unzip -p "$V/retinaface/model.zip" retinaface_resnet50_2020-07-20.pth > "$V/retinaface/retinaface_resnet50.pth" \
  && rm "$V/retinaface/model.zip"

# Human_Anatomy: LVIS minival annotations and 1,203 class texts shipped in upstream source
LVIS_URL=https://raw.githubusercontent.com/Vchitect/VBench/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/VBench-2.0/vbench2/third_party/YOLO-World/data
for file in coco/lvis/lvis_v1_minival_inserted_image_name.json texts/lvis_v1_class_texts.json; do
  curl -fL --retry 3 --create-dirs "$LVIS_URL/$file" -o "$V/YOLO-World/data/$file"
done

# Instance_Preservation: official LoRA (preserve adapter_config.json inside the directory)
conda run -n worldaakit-vbench2 gdown --folder \
  https://drive.google.com/drive/folders/106rnzZvH-VUKkz8dMPFflD6tqtbSgXwh \
  -O "$V/instance_anomaly_detector/model"
```

## Examples

Pick a model YAML from [examples/vbench2/](../../../examples/vbench2/). The example below uses Wan2.2-T2V-A14B, and `--test` covers all 18 dimensions and generates 37 videos in total.

```bash
CONFIG=examples/vbench2/vbench2_wan2.2-a14b.yaml
worldaakit suite plan --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight
worldaakit suite run --config "$CONFIG" --preflight
```

| Model | Standard Dimensions / Prompt | Diversity / Prompt | Full Run Total / Model |
|---|---:|---:|---:|
| Wan2.2 5B / A14B, Cosmos3 Edge / Nano / Super, MiniMax-H3 | 3 | 20 | 3,860 |
| Seedance 2.5 | 1 | 20 | 1,420 |

To reproduce historical 1/20-sampling local experiments, set `samples_per_prompt: 1` and a separate `output_dir` in a copy of the config.

API examples cap new task submissions at 37 per run by default. For a full run, set `VBENCH2_API_BUDGET=1420`. Seedance chooses seeds server-side. See [Seedance 2.5](../models/seedance25.md) for API key setup.

## Results

`scorecard.json` and `result.json` contain:

- Per-dimension scores (0–1)
- Five category scores: `Human_Fidelity_Score`, `Creativity_Score`, `Controllability_Score`, `Commonsense_Score`, `Physics_Score`
- `Total_Score`
