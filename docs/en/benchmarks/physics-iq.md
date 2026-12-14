# Physics-IQ Verified

**T2 World Generation & Prediction** · `physics-iq-verified` · First-frame image-to-video · Evaluates 5-second physical processes against real-world reference videos

Run all commands from the repository root. Complete the [common setup](README.md#common-setup) first. This page covers data, scoring environment, model configurations, and full runs. See also [Generative Models](../generation.md#generative-models) for generator setup.

## Overview

Physics-IQ Verified comprises 66 physical scenes captured from left, center, and right camera views, yielding **198 generation tasks**. Each task supplies a switch frame and a text description to generate the subsequent video. The evaluator compares generated videos against real recordings to measure object placement and motion evolution, normalized against natural variation between repeated real takes. [Official code](https://github.com/google-deepmind/physics-IQ-benchmark) · [Verified dataset](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified)

Each scene and viewpoint has two real recordings labeled `take-1` and `take-2`. Generation uses the 198 switch frames from take 1, while scoring uses all **396 reference videos** across both takes. Models receive only the prompt and first frame, and reference videos remain strictly on the benchmark side.

## Entry Points

| Field | Value |
|---|---|
| Benchmark ID | `physics-iq-verified` |
| Protocol | `generation.image_text_to_video` (`i2v`): takes `prompt` and first-frame `image`, outputs a video |
| Scoring | Bundled Physics-IQ evaluator (no judge model required) |
| Evaluator Code | [`d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48`](https://github.com/google-deepmind/physics-IQ-benchmark/tree/d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48) |

The benchmark owns data, prompts, evaluation workflow, and scoring, while model adapters own loading, preprocessing, and inference. Both sides exchange inputs and videos solely through the protocol above.

| `benchmark.options` | Default | Description |
|---|---|---|
| `data` | `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified` | Data root directory |
| `environment` | `worldaakit-physics-iq` | Scoring environment name or absolute path |
| `prompt_setting` | `bpp` | Base Best Practice Prompt (also supports `op` and `frozen_expanded`) |
| `prompt_file`, `prompt_sha256` | Unset | Path and SHA-256 of frozen expanded prompt JSON |
| `use_asset_negative_prompt` | `true` | Use negative prompts from the expanded prompt asset |
| `n_process` | `4` | Number of parallel scoring worker processes |
| `take` | `1` | Generate using take 1 switch frames |
| `run_name` | `physics-iq-run` | Prefix for evaluator output files |
| `limit`, `allow_partial` | Full dataset, `false` | When fewer than 198 videos are present, `allow_partial=true` reports coverage only and skips the official evaluator |

## Data

Download the switch frames and 30 FPS reference videos from the official dataset. The pinned revision below matches the recorded data files. If access is gated, request access first and run `hf auth login`.

```bash
hf download Anates-Labs-Research/Physics-IQ-Verified --repo-type dataset \
  --revision b65f567dd8446a4076c7f72446335b3c217a8464 \
  --include 'switch-frames/*' 'split-videos/testing/30FPS/*' \
  --local-dir "$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified"
```

```text
worldaakit_data/physics-iq/physics-IQ-benchmark-verified/
├── switch-frames/                 # Contains the 198 take 1 input switch frames
└── split-videos/testing/30FPS/     # 396 reference videos for scoring
```

Models read only the first 198 IDs' switch frames, while the description CSV and evaluator code are bundled with WorldAAKit. Verify the switch frames and reference videos:

```bash
python - <<'PY'
import os
from pathlib import Path

root = Path(os.environ['WORLDAAKIT_DATA']) / 'physics-iq/physics-IQ-benchmark-verified'
for identifier in range(1, 199):
    matches = list((root / 'switch-frames').glob(f'{identifier:04d}_switch-frames_anyFPS_*.jpg'))
    assert len(matches) == 1, f'switch frame {identifier:04d}: found {len(matches)}'
videos = list((root / 'split-videos/testing/30FPS').glob('*.mp4'))
assert len(videos) == 396, f'expected 396 reference videos, found {len(videos)}'
for identifier in range(1, 397):
    matches = list((root / 'split-videos/testing/30FPS').glob(f'{identifier:04d}_testing-videos_30FPS_*.mp4'))
    assert len(matches) == 1, f'reference {identifier:04d}: found {len(matches)}'
print('198 input frames and 396 reference videos found')
PY
```

## Prompts

`bpp` is the official base Best Practice Prompt. The Super and Edge configs use `frozen_expanded` to align with their published expanded-BPP settings, whereas the Nano config uses base BPP. The expanded prompts come from NVIDIA's public asset rather than each model's original submission text ([Super/Nano reference](https://github.com/google-deepmind/physics-IQ-benchmark/issues/75) · [Edge reference](https://github.com/google-deepmind/physics-IQ-benchmark/issues/76)).

The Super and Edge launcher scripts automatically download the pinned 198 expanded prompts and verify their SHA-256. You can also pre-download them manually:

```bash
bash examples/physics-iq-verified/download_prompts.sh
```

Super uses both positive and negative prompts from the asset, while Edge uses positive prompts from the asset paired with the fixed negative prompt in its YAML. Base and expanded configs are run separately.

## Environment and Model Preparation

Prepare the main environment following the [installation guide](../installation.md#install-the-core-environment). Scoring runs on CPU and needs neither a judge model nor a GPU. Install OpenCV and FFmpeg, then run the [H.264 encoding check](../environments.md#physics-iq):

```bash
conda create -n worldaakit-physics-iq -c conda-forge --override-channels \
  python=3.10 opencv ffmpeg 'pandas>=2' 'numpy>=1.23.5' joblib pillow tqdm -y
conda run -n worldaakit-physics-iq python -m pip install -e .
export PHYSICS_IQ_ENV="$(conda run -n worldaakit-physics-iq python -c 'import sys; print(sys.prefix)')"
```

Scoring requires OpenCV's `avc1` encoder, `ffmpeg`, and `ffprobe`. Processing reference videos requires CPU memory and temporary disk space. Set `n_process: 1` in your config on memory-constrained hosts.

Prepare the target model weights and inference environments using the pinned revisions below via `hf download <repo> --revision <rev> --local-dir <dir>`, and install source environments according to each upstream README. Install this repository (`pip install -e .`) inside every environment.

| Model | Weight Repo & Revision | Inference Environment & Assets |
|---|---|---|
| Wan2.2 I2V A14B | `Wan-AI/Wan2.2-I2V-A14B` / `206a9ee1b7bfaaf8f7e4d81335650533490646a3` | [Wan environment](../environments.md) with FlashAttention (code bundled) |
| Cosmos3 Super I2V | `nvidia/Cosmos3-Super-Image2Video` / `580f3f28e33ba93c8d464768876da8c322619aad` | cosmos-framework `cf5d68c00d97ccd2480a2320ed652b92dec63102`, Wan2.2 VAE, audio tokenizer |
| Cosmos3 Edge | `nvidia/Cosmos3-Edge` / `344d602b128d1bbdacb43b08d0a3626f46343e29` | Same as above |
| Cosmos3 Nano | `nvidia/Cosmos3-Nano` / `e59a53c25979a090fa8706c9acc0c254a6e89b92` | Same as above |
| MiniMax H3 FL2VA | `MiniMaxAI/MiniMax-H3` / `42ed227ee7df40d41602854ae760620d6eb651fe` | Persistent SGLang 0.5.20 FL2VA server (weights include `FL2VA/`) |
| LingBot-World v2 causal-fast | `robbyant/lingbot-world-v2-14b-causal-fast` / `5c33dd40b213598c418fd25bff30fdbd23fd38a7` | `Robbyant/lingbot-world-v2` commit `1895d300d8ac936401689b26389f51cbd36530eb`, 8 GPUs |
| Seedance 2.5 | API service | Configure base URL and API key (see [Seedance 2.5](../models/seedance25.md)) |
| Muse Video | Compatible API service | Configure the gateway URL and `MUSE_VIDEO_API_KEY` environment variable |

The Wan2.2 VAE used by Cosmos is `Wan2.2_VAE.pth` from `Wan-AI/Wan2.2-TI2V-5B` revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`. See [RBench Model Weights and Environment Variables](rbench.md#model-weights-and-environment-variables) for additional model environment variables.

### Cosmos Audio Tokenizer

The native Cosmos backend initializes the audio tokenizer even when loading video models. Download NVIDIA's public Nano tokenizer and convert it to native format using the pinned cosmos-framework:

```bash
export COSMOS3_REPO=/absolute/path/to/cosmos-framework
export COSMOS3_ENV=/absolute/path/to/cosmos-environment
export COSMOS_AUDIO_ROOT="$WORLDAAKIT_MODELS/nvidia/Cosmos3-Nano-AudioTokenizer"
export COSMOS_AVAE_DIR="$COSMOS_AUDIO_ROOT/sound_tokenizer"

hf download nvidia/Cosmos3-Nano \
  --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 \
  --include 'sound_tokenizer/config.json' 'sound_tokenizer/diffusion_pytorch_model.safetensors' \
  --local-dir "$COSMOS_AUDIO_ROOT"

printf '%s  %s\n' \
  a8194162a0126753981aa81054ab14382f01776fcc56e96cde4867a87bf4e8da "$COSMOS_AVAE_DIR/config.json" \
  a4b6da5975bf89f6853fe589ad4752d281ac79fbdfad52ea90537fa080b4b9c2 "$COSMOS_AVAE_DIR/diffusion_pytorch_model.safetensors" \
  | sha256sum -c -

git -C "$COSMOS3_REPO" rev-parse HEAD
PYTHONPATH="$COSMOS3_REPO${PYTHONPATH:+:$PYTHONPATH}" "$COSMOS3_ENV/bin/python" -c \
  'import os; from cosmos_framework.inference.common.checkpoints import _materialize_avae_ckpt; _materialize_avae_ckpt(os.environ["COSMOS_AVAE_DIR"])'
```

`git rev-parse` should print the cosmos-framework commit listed in the table above. Conversion produces `avae_48k_noncausal_25hz_64ch.ckpt` and a matching `.json`, shared across Super, Edge, and Nano configs. If both files already exist, the conversion helper reuses them. Use a fresh output directory for the initial conversion.

## Model Configurations and Full Runs

Each command below generates all 198 videos and then runs Verified scoring. YAML paths are relative to `WorldAAKit/`, while other relative paths inside YAML files resolve relative to the YAML file. Output resolution is determined by the model adapter and input aspect ratio, and sizes shown for APIs are requested values.

| Model | Config | Prompt & Generation Parameters |
|---|---|---|
| Wan2.2 I2V A14B | [physics-iq-verified.yaml](../../../examples/physics-iq-verified/physics-iq-verified.yaml) | Base BPP. 81 frames, 16 FPS, 40 steps, guidance 5, shift 3, `size=480*832` max area (actual size computed from input aspect ratio) |
| Cosmos3 Super I2V | [physics-iq-cosmos3-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-verified.yaml) | Expanded BPP. 121 frames, 24 FPS, 720, 16:9, 50 steps, guidance 3, shift 4.75, sigma max 80 (drops first frame) |
| Cosmos3 Edge | [physics-iq-cosmos3-edge-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-edge-verified.yaml) | Expanded BPP. 121 frames, 24 FPS, 480, 16:9, 20 steps, guidance 3.25, shift 12, sigma max 80 (drops first frame) |
| Cosmos3 Nano | [physics-iq-cosmos3-nano-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-nano-verified.yaml) | Base BPP. 121 frames, 24 FPS, 720, 16:9, 50 steps, guidance 3, shift 4.75, sigma max 80 (drops first frame) |
| MiniMax H3 FL2VA | [physics-iq-minimax-h3-verified.yaml](../../../examples/physics-iq-verified/physics-iq-minimax-h3-verified.yaml) | Base BPP. Requests 5 s, short edge 768, aspect ratio `auto`. Server defaults for steps/guidance, with frame count and FPS set by server |
| LingBot-World v2 causal-fast | [physics-iq-lingbot-v2-verified.yaml](../../../examples/physics-iq-verified/physics-iq-lingbot-v2-verified.yaml) | Base BPP. Static camera, requests 93 frames at 16 FPS, `480*832` max area (first 80 frames scored), 4 native timesteps, shift 10, no separate guidance parameter |
| Seedance 2.5 | [physics-iq-seedance2.5-verified.yaml](../../../examples/physics-iq-verified/physics-iq-seedance2.5-verified.yaml) | Base BPP. Requests 5 s, 720p, ratio `adaptive`. Frame count, FPS, and sampling controlled by service |
| Muse Video | [physics-iq-muse-video-verified.yaml](../../../examples/physics-iq-verified/physics-iq-muse-video-verified.yaml) | Base BPP. Requests 5 s and 1280×720; frame count, FPS, and sampling controlled by service |
| VPP2 Stage-1 | [physics-iq-vpp2-stage1-verified.yaml](../../../examples/physics-iq-verified/physics-iq-vpp2-stage1-verified.yaml) | Base BPP. 33 frames, 6 FPS, 30 steps, guidance 4, shift 3, `max_area=99841` (first 30 frames scored) |

### Wan

```bash
export WAN22_CHECKPOINT=/absolute/path/to/Wan2.2-I2V-A14B
export WAN22_ENV=/absolute/path/to/wan-environment
export GENERATION_GPUS=0,1,2,3
bash examples/physics-iq-verified/run_wan22.sh
```

### Cosmos3

```bash
export COSMOS3_REPO=/absolute/path/to/cosmos-framework
export COSMOS3_ENV=/absolute/path/to/cosmos-environment
export COSMOS_WAN_VAE_PATH=/absolute/path/to/Wan2.2_VAE.pth
export COSMOS_AVAE_DIR=/absolute/path/to/sound_tokenizer
export COSMOS3_SUPER_CHECKPOINT=/absolute/path/to/Cosmos3-Super-Image2Video
export COSMOS3_EDGE_CHECKPOINT=/absolute/path/to/Cosmos3-Edge
export COSMOS3_NANO_CHECKPOINT=/absolute/path/to/Cosmos3-Nano

bash examples/physics-iq-verified/run_cosmos3_super.sh
bash examples/physics-iq-verified/run_cosmos3_edge.sh
bash examples/physics-iq-verified/run_cosmos3_nano.sh
```

Run the launcher script(s) for the model(s) you need. `GENERATION_GPUS` sets visible GPUs (defaults are 4 GPUs for Super and 1 GPU for Edge and Nano). `COSMOS_AVAE_DIR` must contain `avae_48k_noncausal_25hz_64ch.ckpt` and its companion JSON.

### MiniMax H3 FL2VA

Follow the [SGLang installation guide](https://docs.sglang.io/docs/get-started/install) to prepare an SGLang 0.5.20 environment supporting MiniMax H3 along with `ffmpeg` and `ffprobe`. Start the persistent server and keep it running:

```bash
export MINIMAX_CHECKPOINT=/absolute/path/to/MiniMax-H3
export MINIMAX_H3_ENV=/absolute/path/to/minimax-environment
export MINIMAX_BASE_URL=http://127.0.0.1:30010
CUDA_VISIBLE_DEVICES=0,1,2,3 "$MINIMAX_H3_ENV/bin/sglang" serve \
  --model-path "$MINIMAX_CHECKPOINT" --model-variant fl2va \
  --num-gpus 4 --ulysses-degree 4 --performance-mode speed \
  --host 127.0.0.1 --port 30010
```

In a second terminal inside `WorldAAKit/`, export the same environment variables plus `PHYSICS_IQ_ENV`, then run:

```bash
bash examples/physics-iq-verified/run_minimax_h3.sh
```

The server process must be able to read the absolute paths of first-frame images passed by the framework, and `MINIMAX_H3_ENV` must provide `ffmpeg` and `ffprobe` (or point `VIDEO_FFMPEG` and `VIDEO_FFPROBE` to their executables).

### LingBot

```bash
export LINGBOT_CHECKPOINT=/absolute/path/to/lingbot-world-v2-14b-causal-fast
export LINGBOT_REPO=/absolute/path/to/lingbot-world-v2
export LINGBOT_ENV=/absolute/path/to/lingbot-environment
export GENERATION_GPUS=0,1,2,3,4,5,6,7
bash examples/physics-iq-verified/run_lingbot_world_v2.sh
```

### Seedance 2.5

```bash
export SEEDANCE_BASE_URL=https://your-seedance-provider.example/v1
export SEEDANCE_API_KEY=your-api-key
export CONFIRM_PAID_GENERATION=1
bash examples/physics-iq-verified/run_seedance25.sh
```

Use your provider's actual endpoint URL and API key. Server-side model versions and unspecified generation parameters are determined by the provider and should be recorded alongside actual output metadata.

### Muse Video

Configure a compatible Muse Video gateway and API key. Generation incurs charges; do not put keys in configuration files or commit them.

```bash
export MUSE_VIDEO_BASE_URL=https://your-provider.example/v1
read -rs -p 'Muse API key: ' MUSE_VIDEO_API_KEY; echo
export MUSE_VIDEO_API_KEY
export CONFIRM_PAID_GENERATION=1
bash examples/physics-iq-verified/run_muse_video.sh
```

The [Muse configuration](../../../examples/physics-iq-verified/physics-iq-muse-video-verified.yaml) uses base BPP, a 5-second request and 1280×720 output size. The provider determines the backend model version and actual generation parameters.

### VPP2

`vpp2-stage1-49f` loads the Stage-1 checkpoint, and the Physics-IQ config generates **33 frames at 6 FPS**. The evaluator preserves the original frame rate and trims the first 30 frames (RBench configs still generate 49 frames). Follow [VPP2 Weights and Environment](rbench.md#vpp2-weights-and-environment) to prepare the source repo, Stage-1 checkpoint, and shared Wan2.1 encoders/VAE, then run:

```bash
export VPP2_REPO=/absolute/path/to/video-prediction-policy-2
export VPP2_CHECKPOINT=/absolute/path/to/vpp2-video-stage1-49f.pth
export VPP2_WAN_MODEL_DIR=/absolute/path/to/Wan2.1-I2V-14B-480P
export VPP2_ENV=/absolute/path/to/vpp2-environment
worldaakit suite run --config examples/physics-iq-verified/physics-iq-vpp2-stage1-verified.yaml --preflight
```

Historical standalone experiments encoded the first 30 frames directly, whereas the current pipeline saves 33 frames and lets the evaluator trim and re-encode the first 5 seconds, so minor video-encoding differences may occur.

## Scoring and Results

Full scoring requires all 198 videos, each at least 5 seconds long with a consistent frame rate. The evaluator preserves frame rate while trimming the first 5 seconds. Fewer than 198 videos fails by default, or reports coverage only and skips official evaluation when `allow_partial=true`. Converted reference videos and binary masks are generated inside the scoring run's private cache.

| Metric | Range | Calculation |
|---|---|---|
| `physics_iq_verified` | 0–100 | Computes four normalized sub-scores per scene/view, clips each to 0–1, takes their equal-weight mean, averages over all scene-views, and multiplies by 100 (corresponds to official `final_score_view`) |
| `score_spatial_view` | 0–1 | Per-view normalized Spatial IoU sub-score |
| `score_spatiotemporal_view` | 0–1 | Per-view normalized Spatiotemporal IoU sub-score |
| `score_weighted_spatial_view` | 0–1 | Per-view normalized Weighted Spatial IoU sub-score |
| `score_mse_view` | 0–1 | Per-view normalized MSE sub-score (higher is better) |
| `coverage` | 0–1 | Sample count divided by 198 |
| `official_evaluator_skipped` | `1` (when partial) | Generation and coverage only (official evaluator was not run) |

Summary metrics are written to `scorecard.json` and `result.json` in the run unit. `official/physics-iq-verified/summary.json` stores the scoring summary, and `official/physics-iq-verified/evaluator/physics-IQ-benchmark-verified/results/` contains per-scene CSVs and `<run_name>_metrics.json`. Keeping the YAML's output directory allows reruns to reuse completed framework caches.
