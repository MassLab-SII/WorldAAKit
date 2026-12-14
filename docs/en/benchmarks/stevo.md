# StEvo-Bench

**T3 Interactive World Response** · First-frame image-to-video · Evaluates state evolution during occlusion, controllability, and video quality

Run all commands from the repository root. Complete the [common setup](README.md#common-setup) first. This page covers data, scoring, and full runs. See [Generative Models](../generation.md#generative-models) for model weights and inference environments.

## Overview

StEvo evaluates whether physical processes continue evolving while an object is occluded by cardboard, a curtain, or darkness, and whether the object reappears in the physically expected state once visibility returns. Each task provides a generation prompt, a first frame, and evaluation criteria. The generator receives the prompt and first frame, while the judge evaluates the generated video against the task criteria for observation control, action control, state progress, physical plausibility, and scene coherence. [Official code](https://github.com/jhanliufu-personal/STEVO-Bench)

WorldAAKit evaluates all **221 public tasks**, and the judge prompts and parsing logic are pinned to official commit `fea2da8405c9983326ad4b029bd3079312f5a73a` and distributed with WorldAAKit.

## Entry Points

| Field | Value |
|---|---|
| `stevo-i2v` | `generation.image_text_to_video`: takes raw `video_WM` prompt and first frame, outputs a video |
| `stevo-camera` | `generation.camera_to_video`: takes first frame plus camera intrinsics/extrinsics, defaulting to `camera_WM` (overridable to `video_WM` via `prompt_field`) |
| Local Judge | Qwen3.8-Flash-Next served via SGLang's video endpoint |
| Official Web Judge | Gemini |

Common options live under `benchmark.options`:

| Option | Full Config Value | Description |
|---|---|---|
| `data` | `${STEVO_DATA}` | Data root directory |
| `ensemble_size` | `3` | Number of judge votes per video criterion |
| `camera_controlled` | `false` for I2V, `true` for camera | Whether to apply camera-control criteria |
| `prompt_field` | `video_WM` for I2V, `camera_WM` for camera | Selects the generation prompt field (the static-camera LingBot example uses `video_WM`) |
| `camera_motion` | `trajectory` (`fixed` in the LingBot example) | Selects historical camera trajectories or a static camera. Override default trajectories/mappings via `camera_actions` / `camera_mapping` |
| `fallback_prompt` | `true` by default for camera (`false` in the LingBot example) | Whether to fall back to `video_WM` when the camera prompt is empty |
| `judge` | `qwen-native-video-api` | Served model name, checkpoint, endpoint URL, and video decoding parameters. When `expected_checkpoint` is set, verifies the served model ID against `/v1/models` |

## Data

```bash
hf download JhanLiufu/StEvo-Bench --repo-type dataset \
  --revision c8ef434085b03e6c5d37ee3cc629d240eda16fdf \
  --local-dir "$WORLDAAKIT_DATA/stevo"
export STEVO_DATA="$WORLDAAKIT_DATA/stevo"
```

Preserve the official filenames and directory hierarchy (initial frames are PNG or JPEG):

```text
stevo/
├── image_implied/<task_id>/<task_id>.yaml
├── image_implied/<task_id>/<task_id>_init_frame.<ext>
├── simple_trigger/<task_id>/<task_id>.yaml
└── simple_trigger/<task_id>/<task_id>_init_frame.<ext>
```

After installing the main environment, verify the task count and initial frame references:

```bash
python -c 'from worldaakit.benchmarks._backends.stevo.protocol import discover_tasks; import os; print("StEvo tasks:", len(discover_tasks(os.environ["STEVO_DATA"])))'
# Pinned revision contains 221 tasks.
```

Full configs cover all tasks across both directories. Generation preserves the original prompts and first frames. Filter tasks via `benchmark.options.task_ids` or `limit` (results always record actual coverage).

## Environment and Judge

```bash
conda activate worldaakit-core
python -m pip install -e '.[stevo]'
export STEVO_OUTPUT_DIR=/absolute/path/to/results/stevo
export STEVO_JUDGE_CHECKPOINT=/absolute/path/to/Qwen3.8-Flash-Next
export STEVO_JUDGE_API_MODEL="$STEVO_JUDGE_CHECKPOINT"
export STEVO_JUDGE_API_URL=http://127.0.0.1:18038/v1
```

Reference judge deployment uses **SGLang 0.5.20 in BF16 with 8-GPU tensor parallelism**. Videos are submitted by file path and decoded server-side at **1 FPS** with `max_pixels=200704`, while the first frame is provided separately. Both the scoring process and the judge server must have access to the same media file paths. Launch the server as follows:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m sglang.launch_server \
  --model-path "$STEVO_JUDGE_CHECKPOINT" --served-model-name "$STEVO_JUDGE_API_MODEL" \
  --host 127.0.0.1 --port 18038 --tp-size 8 --dtype bfloat16 \
  --mem-fraction-static 0.85 --context-length 32768 --max-running-requests 64 \
  --chunked-prefill-size 8192 --enable-multimodal --reasoning-parser qwen3 \
  --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 8 16 32 48 64 \
  --disable-prefill-cuda-graph --moe-runner-backend triton
```

State Progress requires unanimous passage across all 3 votes, while the other four dimensions use majority vote. Passing all five dimensions counts as joint success. Each video criterion is voted on 3 times using the bundled official prompts and parser.

## Examples

All configs below cover all 221 tasks using the Qwen judge above. Export the environment variables for your chosen model and point `CONFIG` to the corresponding YAML.

| Config | Target Model / Use Case | Generation Settings |
|---|---|---|
| [stevo-wan2.2-qwen.yaml](../../../examples/stevo/stevo-wan2.2-qwen.yaml) | Wan2.2 I2V A14B | 81 frames, 16 FPS, 40 steps, guidance=[3.5,3.5], shift=5 |
| [stevo-cosmos3-super-qwen.yaml](../../../examples/stevo/stevo-cosmos3-super-qwen.yaml) | Cosmos Super | 189 frames, 24 FPS, 480, 35 steps, guidance=6, shift=10 |
| [stevo-cosmos3-nano-qwen.yaml](../../../examples/stevo/stevo-cosmos3-nano-qwen.yaml) | Cosmos Nano | Same as Super |
| [stevo-cosmos3-edge-qwen.yaml](../../../examples/stevo/stevo-cosmos3-edge-qwen.yaml) | Cosmos Edge | 121 frames, 24 FPS (otherwise same as Super) |
| [stevo-minimax-h3-qwen.yaml](../../../examples/stevo/stevo-minimax-h3-qwen.yaml) | MiniMax H3 FL2VA | Persistent server. Requests 5 s, short edge 768, ratio `auto` |
| [stevo-seedance2.5-qwen.yaml](../../../examples/stevo/stevo-seedance2.5-qwen.yaml) | Seedance 2.5 | Requests 5 s, 720p, ratio `adaptive` |
| [stevo-matrix-qwen.yaml](../../../examples/stevo/stevo-matrix-qwen.yaml) | Matrix camera-conditioned generation | 3 blocks, 253 frames, 16 FPS |
| [stevo-vpp2-qwen.yaml](../../../examples/stevo/stevo-vpp2-qwen.yaml) | VPP2 Stage-1 | 49 frames, 6 FPS, 30 steps, guidance=4, shift=3 |
| [stevo-lingbot-v2-qwen.yaml](../../../examples/stevo/stevo-lingbot-v2-qwen.yaml) | LingBot causal-fast, static camera | 253 frames, 16 FPS, full `video_WM` |
| [stevo-muse-qwen.yaml](../../../examples/stevo/stevo-muse-qwen.yaml) | Muse Video | Request 5 seconds, 1280×720 through the configured compatible API gateway |
| [stevo-recorded-qwen.yaml](../../../examples/stevo/stevo-recorded-qwen.yaml) | Scoring pre-generated videos | Reads recorded videos and input metadata |

Required environment variables per model (see [Generative Models](../generation.md#generative-models) and [RBench Model Weights and Environment Variables](rbench.md#model-weights-and-environment-variables) for checkpoint and environment preparation):

| Model | Required Environment Variables |
|---|---|
| Wan | `WAN_CHECKPOINT`, `WAN_ENV`, `WAN_GPUS` |
| Cosmos (3 variants) | `COSMOS3_REPO`, `COSMOS3_ENV`, `COSMOS3_SUPER_CHECKPOINT` / `COSMOS3_NANO_CHECKPOINT` / `COSMOS3_EDGE_CHECKPOINT`, `COSMOS_WAN_VAE_PATH`, `COSMOS_AVAE_DIR`, `GENERATION_GPUS` |
| MiniMax | `MINIMAX_CHECKPOINT`, `MINIMAX_H3_ENV`, `MINIMAX_BASE_URL`. Launch the server first per [Physics-IQ MiniMax H3 FL2VA](physics-iq.md#minimax-h3-fl2va) |
| Seedance | Set `SEEDANCE_BASE_URL` and `SEEDANCE_API_KEY` (see [Seedance 2.5](../models/seedance25.md)) |
| LingBot causal-fast | `LINGBOT_CHECKPOINT`, `LINGBOT_REPO`, `LINGBOT_ENV`, `LINGBOT_GPUS` (8 GPUs), `VIDEO_FFMPEG` |
| Matrix | `MATRIX_RUNTIME`, `MATRIX_CHECKPOINT`, `MATRIX_WAN_DIR`, `MATRIX_DA3_DIR`, `MATRIX_ENV` |
| VPP2 | `VPP2_REPO`, `VPP2_CHECKPOINT`, `VPP2_WAN_MODEL_DIR`, `VPP2_ENV`, `VPP2_GPUS` |
| Muse Video | `MUSE_VIDEO_BASE_URL`, `MUSE_VIDEO_API_KEY` |
| Recorded videos | `STEVO_RECORDED_DIR`, `STEVO_SOURCE_MODEL` |

Cosmos and MiniMax also require `VIDEO_FFMPEG` and `VIDEO_FFPROBE` set to absolute executable paths. Cosmos configs preserve all output frames without Physics-IQ's first-frame removal or 5-second trimming.

For example, with Wan — after preparing the [official Wan backend environment](../environments.md#wan-official-backend), weights, and the judge server above:

```bash
export WAN_CHECKPOINT="$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN_ENV=/absolute/path/to/wan-environment
export WAN_GPUS=0,1,2,3,4,5,6,7
CONFIG=examples/stevo/stevo-wan2.2-qwen.yaml
# CONFIG=examples/stevo/stevo-cosmos3-edge-qwen.yaml
# CONFIG=examples/stevo/stevo-minimax-h3-qwen.yaml
# CONFIG=examples/stevo/stevo-seedance2.5-qwen.yaml
# CONFIG=examples/stevo/stevo-muse-qwen.yaml

worldaakit suite plan --config "$CONFIG"
worldaakit suite setup --config "$CONFIG"
worldaakit suite doctor --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

The commands above evaluate all 221 tasks. To switch models, select the corresponding YAML from the table and prepare its weights and environment variables per [Generative Models](../generation.md#generative-models). Rerunning with the same config, inputs, and output directory reuses validated completed stages.

Generation and scoring can also be split: pass `--skip-score` to generate videos first, then pass `--score-from /absolute/path/to/generation/run` to score the saved predictions. Alternatively, use the helper script `examples/stevo/run.sh wan22|matrix|muse|recorded plan|setup|doctor|run [--test]` (`--test` defaults to at most 8 tasks). Pre-generated videos can be imported with the recorded config using `recorded/<task_id>/vision.mp4` and `input.json` (recording the actual prompt and first-frame path).

Muse uses a compatible video API gateway. Set `MUSE_VIDEO_BASE_URL` to its API root (including `/v1`) and provide the credential through `MUSE_VIDEO_API_KEY`. Select `examples/stevo/stevo-muse-qwen.yaml` and run the commands above to generate and score all 221 tasks. Generation uses `seconds: 5`, `size: 1280x720`, the original `video_WM`, and the initial image.

## Results

`metrics` in `scorecard.json` and `result.json` contains the following percentage metrics (%):

| Metric | Calculation |
|---|---|
| `paper_state_progress_all_pct` | State Progress passes ÷ judged count (corresponds to official State Progress) |
| `paper_physical_plausibility_all_pct` | Physically plausible count ÷ judged count |
| `paper_coherence_all_pct` | Coherence passes ÷ judged count |
| `paper_observation_control_all_pct`, `paper_action_control_all_pct` | Respective control passes ÷ judged count |
| `paper_joint_control_and_task_success_all_pct` | All-five-passed count ÷ judged count |
| `paper_task_success_controlled_pct` | All-five-passed count ÷ count passing both control criteria |

`paper_dataset_coverage` is the judged count divided by the dataset task count. `official/<benchmark_id>/summary.json` stores the summary, `per_task/<task_id>/labels.json` stores per-vote labels, prompts, and raw judge responses, and `upstream_` fields additionally record the public codebase's majority-vote convention.
