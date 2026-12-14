# RBench

**T3 Interactive World Response** · `rbench-i2v` · First-frame image-to-video · Qwen VLM scoring and motion metrics across 5 robotic task categories and 4 robot embodiments

Run all commands from the repository root. Complete the [common setup](README.md#common-setup) first. This page covers single-round full-dataset configurations per model and the "Generation → Qwen Scoring → Motion Scoring → Nine-Category Aggregation" workflow. See [Generative Models](../generation.md#generative-models) for model installation and the [Environments Guide](../environments.md) for isolated environments.

## Overview

RBench provides **650 images paired with English instructions** to evaluate how accurately generated videos depict robots executing specified manipulations: 50 cases for each of 5 task categories and 100 cases for each of 4 embodiments. Inputs use `prompt detailed` (falling back to `prompt` when empty), with leading and trailing whitespace stripped by the adapter and first-frame constraints in the instruction preserved verbatim. Models receive `prompt` and `image` and return a video, while task grouping, judge questions, and metrics remain on the benchmark side.

[Official code & paper](https://github.com/DAGroup-PKU/ReVidgen/tree/b03df27f0376faa148dcd8cd620a1989a32ca979) · [Pinned dataset revision](https://huggingface.co/datasets/DAGroup-PKU/RBench/tree/6bdccf349ff5a8f68302428351e94f34ecd62450)

| Group | Description | Count |
|---|---|---:|
| `common_manipulation` | Common manipulation | 50 |
| `long-horizon_planning` | Long-horizon planning | 50 |
| `multi-entity_collaboration` | Multi-entity collaboration | 50 |
| `spatial_relationship` | Spatial relationship | 50 |
| `visual_reasoning` | Visual reasoning | 50 |
| `dual_arm`, `single_arm`, `quad`, `humanoid` | Dual-arm, single-arm, quadruped, humanoid | 100 each |

## Entry Points

After preparing the target model, Qwen judge, and motion scoring environments, launch the full evaluation with [run_full.py](../../../examples/rbench/run_full.py). It uses the framework's `SuiteRunner` to run generation, Qwen scoring, motion scoring, and final aggregation sequentially, wiring manifests and result directories automatically:

```bash
python examples/rbench/run_full.py examples/rbench/wan2.2-a14b.yaml --setup --preflight
```

To switch models, replace the config path with the corresponding YAML listed below. The host running the unified pipeline must have the GPUs required by both the target model and the judge (the reference scoring configs use 4× H200 141 GB, and LingBot generation uses 8 GPUs). `--setup` prepares the pinned upstream sources declared by each stage, and `--preflight` checks all stage environments before generation begins. All stages operate on the exact same batch of videos. The model owns loading, preprocessing, and inference while the benchmark owns data and scoring, connected via `generation.image_text_to_video` (endpoint `i2v`).

The unified runner writes `rbench-full.json`, containing final metrics along with the generation, Qwen, motion, and aggregation output directories (under `evaluation/` inside the chosen YAML's output directory by default, or under `RBENCH_SCORE_OUTPUT_DIR` if set). Any stage failure halts downstream stages. After fixing the issue, rerunning the same command reuses cached predictions and scores. Full runs with fewer than 650 videos stop before scoring. The unified entry point scores the videos returned directly by the model. When pre-generated clips require post-processing or when an API model (such as Seedance) has missing samples, use the staged workflow below to complete video preparation and coverage checks first.

Common options live under `benchmark.options`.

| Option | Default / Role |
|---|---|
| `data` | `$WORLDAAKIT_DATA/rbench`, containing `imgs/` and `prompts/` |
| `groups` | All 9 groups (accepts a single group name or a list of group names) |
| `limit` | Full dataset (available on the generation entry point only) |
| `prompt_setting` | `detailed` (alternatively `original`) |
| `export_name` | `GeneratedVideo`, model tag used in video and score directories |
| `judge_model`, `judge_revision` | Qwen3-VL-235B-A22B-Instruct and the pinned weight revision below |
| `max_new_tokens` | `1024` |
| `gpus`, `max_memory_gib` | Scoring GPUs and per-GPU memory limit (separate from generator GPU options) |
| `checkpoints` | Checkpoint root directory for the motion entry point |
| `results_sources` | Existing Qwen results directory, or a `{group: directory}` mapping |
| `motion_results` | Motion results directory for the combined entry point, or a mapping covering all 4 embodiments |

The provided examples generate once per input. The paper averages across 3 generations per input, so results record `replicates: 1` and `protocol_complete: false`—note single-round runs when reporting. Duration and FPS are governed by each model config. See [Per-Model Generation Configurations](#per-model-generation-configurations) for full-run settings.

## Data

```bash
export RBENCH_DATA="$WORLDAAKIT_DATA/rbench"
hf download DAGroup-PKU/RBench --repo-type dataset \
  --revision 6bdccf349ff5a8f68302428351e94f34ecd62450 \
  --include 'imgs/**' 'prompts/**' --local-dir "$RBENCH_DATA"
```

```text
rbench/
├── prompts/
│   ├── common_manipulation_prompts.json
│   └── <group>_prompts.json       # 9 files in total
└── imgs/
    ├── common_manipulation/common_manipulation_0001.jpg
    └── <group>/<case_id>.<ext>    # 650 images referenced by image_path in JSON
```

After installing the main environment, validate group counts, case IDs, image references, and SHA-256 digests, and save an input inventory:

```bash
python - <<'PY'
import hashlib, json, os
from pathlib import Path
from worldaakit.benchmarks._backends.rbench.official import GROUP_COUNTS, prompts
root = Path(os.environ['RBENCH_DATA']).resolve()
inventory = []
for group in GROUP_COUNTS:
    for row in prompts(root, group):
        image = (root / 'imgs' / row['image_path']).resolve()
        assert image.is_relative_to(root / 'imgs') and image.is_file(), image
        text = row.get('prompt detailed') or row.get('prompt')
        assert isinstance(text, str) and text.strip(), row['name']
        inventory.append(dict(case_id=row['name'], group=group, prompt=text.strip(),
                              image=str(image), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
assert len(inventory) == len({r['case_id'] for r in inventory}) == 650
Path('rbench-input-inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2))
print('650 inputs verified; rbench-input-inventory.json written')
PY
```

RBench scoring scripts are fetched by `suite setup` at ReVidgen commit **`b03df27f0376faa148dcd8cd620a1989a32ca979`**. The generation entry point requires only the dataset. Scoring environments also rely on `eval/` and `pkgs/` from that source checkout. On offline GPU nodes, run setup on a connected node first.

## Environment

### Main Environment and Generator

Create `worldaakit-core` and install `pip install -e .` per the [installation guide](../installation.md#install-the-core-environment). The main environment handles CLI execution, data loading, and run tracking. Generators may run in isolated environments. Below is the setup for the Wan A14B example:

```bash
conda create -n worldaakit-wan python=3.10 -y
conda run -n worldaakit-wan python -m pip install -e '.[wan]'
conda run -n worldaakit-wan python -m pip install flash-attn --no-build-isolation
hf download Wan-AI/Wan2.2-I2V-A14B \
  --revision 206a9ee1b7bfaaf8f7e4d81335650533490646a3 \
  --local-dir "$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN22_A14B_CHECKPOINT="$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN22_ENV=worldaakit-wan
```

Building FlashAttention requires a CUDA toolkit matching Torch/CUDA. If you already have a compatible environment, point directly to its absolute path. The official Wan backend is pinned to `Wan-Video/Wan2.2@42bf4cfaa384bc21833865abc2f9e6c0e67233dc`, bundled with the framework, and expects weights in the official format. For weights, environments, and API setup of other integrated generators, see [per-model RBench examples](../../../examples/rbench/README.md) and [Generative Models](../generation.md#generative-models). Seedance reads `SEEDANCE_API_KEY` from `.env` (see [Seedance 2.5](../models/seedance25.md)).

### Model Weights and Environment Variables

Set the variables for your selected row. `*_ENV` may be a Conda environment name or an absolute path to an environment with the upstream dependencies installed, and every environment must be able to import `worldaakit` from this repository. Cosmos loads the official pipeline inside its environment, MiniMax connects to a persistent server, and LingBot launches via 8-GPU `torchrun`. After preparing an environment, run `suite doctor` on the selected config first.

| Model | Required Variables & Setup |
|---|---|
| Wan A14B | `WAN22_A14B_CHECKPOINT`, `WAN22_ENV`, using download and install commands above (4 GPUs) |
| Cosmos Super / Nano / Edge | `COSMOS3_REPO` pointing to cosmos-framework, `COSMOS3_ENV`, `COSMOS3_SUPER_CHECKPOINT` / `COSMOS3_NANO_CHECKPOINT` / `COSMOS3_EDGE_CHECKPOINT`, `COSMOS_WAN_VAE_PATH` pointing to Wan VAE, `COSMOS_AVAE_DIR` containing `avae_48k_noncausal_25hz_64ch.ckpt` and matching JSON, and `GENERATION_GPUS` for visible GPUs |
| MiniMax H3 | `MINIMAX_H3_CHECKPOINT` (with `FL2VA/`), `MINIMAX_H3_ENV` (SGLang 0.5.20), and `MINIMAX_H3_BASE_URL`. Both server and client must access absolute input image paths, with `ffmpeg`/`ffprobe` on `PATH` |
| LingBot Causal Fast | `LINGBOT_V2_REPO`, `LINGBOT_V2_ENV`, `LINGBOT_V2_CHECKPOINT` (with `transformers/`, T5, VAE), and `LINGBOT_FFMPEG` (absolute executable path), using 8 GPUs |
| Seedance 2.5 | Set `SEEDANCE_API_KEY` in `.env` (configured concurrency 5) |
| VPP2 Stage-1 | `VPP2_REPO`, `VPP2_CHECKPOINT` (49f checkpoint file), `VPP2_WAN_MODEL_DIR`, and `VPP2_ENV` (see [VPP2 Weights and Environment](#vpp2-weights-and-environment)) |

Pinned revisions are listed below. Download weights with `hf download <repo> --revision <rev> --local-dir <dir>` into the checkpoint paths above. When building source environments, check out the pinned commit and follow that revision's upstream README. For downloading and converting the Cosmos audio tokenizer, see [Physics-IQ Cosmos Audio Tokenizer](physics-iq.md#cosmos-audio-tokenizer).

| Model | Weight Repo / Revision | Source Commit |
|---|---|---|
| Cosmos Super I2V | `nvidia/Cosmos3-Super-Image2Video` / `580f3f28e33ba93c8d464768876da8c322619aad` | cosmos-framework `cf5d68c00d97ccd2480a2320ed652b92dec63102` |
| Cosmos Nano | `nvidia/Cosmos3-Nano` / `e59a53c25979a090fa8706c9acc0c254a6e89b92` | Same as above |
| Cosmos Edge | `nvidia/Cosmos3-Edge` / `344d602b128d1bbdacb43b08d0a3626f46343e29` | Same as above |
| MiniMax H3 FL2VA | `MiniMaxAI/MiniMax-H3` / `42ed227ee7df40d41602854ae760620d6eb651fe` | SGLang server version 0.5.20 |
| LingBot Causal Fast | `robbyant/lingbot-world-v2-14b-causal-fast` / `5c33dd40b213598c418fd25bff30fdbd23fd38a7` | `Robbyant/lingbot-world-v2` `1895d300d8ac936401689b26389f51cbd36530eb` |

The MiniMax generation YAML connects to a running server. Start the SGLang 0.5.20 server in a separate process and keep it running before invoking the suite:

```bash
export MINIMAX_H3_BASE_URL=http://127.0.0.1:30010
conda activate "$MINIMAX_H3_ENV"
CUDA_VISIBLE_DEVICES=0,1,2,3 sglang serve \
  --model-path "$MINIMAX_H3_CHECKPOINT" --model-variant fl2va \
  --num-gpus 4 --ulysses-degree 4 --performance-mode speed \
  --host 0.0.0.0 --port 30010
```

Requests pin `short_edge=768`, `aspect_ratio=auto`, and `duration_seconds=5`. Historical requests did not pass server-side steps or guidance, so reproductions rely on the pinned server version's defaults and save `/model_info` and `/server_info`. LingBot runs its native `causal_fast` sampling path with a static camera, 93 raw frames, `chunk_size=4`, `local_attn_size=18`, `sink_size=6`, and `480*832` max area, exporting the first 80 frames at 16 FPS. Steps and guidance are not passed as request parameters.

### VPP2 Weights and Environment

VPP2 uses the zero-shot Stage-1 video prediction path from the [official repository](https://github.com/roboterax/video-prediction-policy-2/tree/a103a1e1784d3e45014549a82238894d3ed85959). The model ID is `vpp2-stage1-49f`, accepting only an image and text without robotic prompt templates. It generates 49 frames at 6 FPS (preserving its native 8.1667-second horizon) with 30 steps, guidance 4, sigma shift 3, and `max_area=99841` with upstream aspect-preserving resizing. This path loads the Stage-1 video DiT and shared Wan2.1 encoders/VAE without loading an action policy.

```bash
export VPP2_REPO=/absolute/path/to/video-prediction-policy-2
export VPP2_WAN_MODEL_DIR="$WORLDAAKIT_MODELS/Wan-AI/Wan2.1-I2V-14B-480P"
export VPP2_CHECKPOINT="$WORLDAAKIT_MODELS/Haodong082399/VPP2/checkpoints_video/vpp2-video-stage1-49f.pth"
export VPP2_ENV=worldaakit-vpp2

git clone https://github.com/roboterax/video-prediction-policy-2.git "$VPP2_REPO"
git -C "$VPP2_REPO" checkout a103a1e1784d3e45014549a82238894d3ed85959
conda create -n worldaakit-vpp2 python=3.10 -y
conda activate worldaakit-vpp2
# First install CUDA-matching Torch/Torchvision per docs/robodojo.md in the pinned checkout.
python -m pip install -r "$VPP2_REPO/requirements.txt"
# Install framework core dependencies from the WorldAAKit repo root:
python -m pip install -e .
conda activate worldaakit-core

hf download Haodong082399/VPP2 \
  --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include 'checkpoints_video/vpp2-video-stage1-49f.pth' \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --revision 6b73f84e66371cdfe870c72acd6826e1d61cf279 \
  --include 'config.json' 'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' \
    'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth' 'google/umt5-xxl/**' \
  --local-dir "$VPP2_WAN_MODEL_DIR"
sha256sum "$VPP2_CHECKPOINT"
```

The Stage-1 file SHA-256 must match `7c39effb224318c24584b07c866f465d1d6e080cf79fbc812aba5f3388e08f9f`. On load, the adapter verifies both the source commit and the checkpoint SHA-256, and fully decodes each generated video to verify 49 frames at 6 FPS before returning. Parameters and source identity are recorded in generation provenance. The checkpoint is ~65.6 GB, so the initial load includes file hashing overhead.

### Qwen Judge

```bash
conda create -n worldaakit-rbench-vlm python=3.10 -y
conda run -n worldaakit-rbench-vlm python -m pip install -e '.[hf]'
conda run -n worldaakit-rbench-vlm python -m pip install \
  openai opencv-python qwen-vl-utils pandas scipy scikit-learn matplotlib tqdm
hf download Qwen/Qwen3-VL-235B-A22B-Instruct \
  --revision 710c13861be6c466e66de3f484069440b8f31389 \
  --local-dir "$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct"
export RBENCH_JUDGE_MODEL="$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct"
export RBENCH_VLM_ENV=worldaakit-rbench-vlm
```

Reference setup: 4× H200 (141 GB) with `device_map=auto`, `max_new_tokens=1024`, `torch.manual_seed(42)` before loading (Torch 2.6.0+cu124, Transformers 5.15.1). The framework records actual software versions, `generation_config`, device map, and video hashes in `judge_evidence.json`. Decoding inherits the checkpoint's `generation_config` rather than forcing greedy decoding. Adjust `benchmark.options.gpus` and `max_memory_gib` when using a different GPU topology.

### Motion Scoring

Motion scoring uses a separate environment so Q-Align dependencies do not conflict with Qwen3-VL. Install the upstream packages in the pinned order:

```bash
git clone https://github.com/DAGroup-PKU/ReVidgen.git /absolute/path/to/ReVidgen
git -C /absolute/path/to/ReVidgen checkout b03df27f0376faa148dcd8cd620a1989a32ca979
export REVIDGEN=/absolute/path/to/ReVidgen
conda create -n worldaakit-rbench-motion python=3.10.18 -y
conda activate worldaakit-rbench-motion
python -m pip install torch==2.5.1 torchvision==0.20.1
cd "$REVIDGEN/pkgs/Grounded-Segment-Anything"
python -m pip install -e segment_anything
python -m pip install --no-build-isolation -e GroundingDINO
python -m pip install -r requirements.txt
cd "$REVIDGEN/pkgs/Grounded-SAM-2"
python -m pip install -e .
cd "$REVIDGEN/pkgs/Q-Align"
python -m pip install -e .
cd "$REVIDGEN/pkgs"
python -m pip install -r requirements.txt
# Return to the WorldAAKit repository root:
cd /absolute/path/to/WorldAAKit
python -m pip install -e .
conda activate worldaakit-core
hf download DAGroup-PKU/RBench --repo-type dataset \
  --revision 6bdccf349ff5a8f68302428351e94f34ecd62450 \
  --include 'checkpoints/**' --local-dir "$WORLDAAKIT_MODELS/rbench"
export RBENCH_MOTION_CHECKPOINTS="$WORLDAAKIT_MODELS/rbench/checkpoints"
export RBENCH_MOTION_ENV=worldaakit-rbench-motion
```

Preserve the checkpoint layout: `BERT/google-bert/bert-base-uncased/`, `GroundingDino/groundingdino_swinb_cogcoor.pth`, `SAM/sam2.1_hiera_large.pt`, `Cotracker/scaled_offline.pth`, and `q-future/one-align/`. Building the GroundingDINO extension requires a CUDA build toolchain. Run `suite setup` and `suite doctor` before formal scoring. Input evidence for scripts and checkpoints is stored with the results.

## Examples

### Select a Model and Run Full Evaluation

Formal Wan generation uses [wan2.2-a14b.yaml](../../../examples/rbench/wan2.2-a14b.yaml): 40 steps, `size=1280*720`, `max_area=921600`, 81 frames, 16 FPS, UniPC, shift 5, and guidance `[3.5,3.5]`. RBench [paper Appendix C.2](https://arxiv.org/html/2601.15282v1#A3.SS2) evaluates Wan A14B at 1280×720, 81 frames, 16 FPS with official defaults, and in the pinned Wan source `configs/wan_i2v_A14B.py`, default steps is 40. The VPP2 RBench config sets seed 42 to match the historical full run; other configs use adapter defaults.

Every config below covers all 9 groups (650 inputs), 1 generation per input, with no `limit`. Pick a row, set `CONFIG`, prepare its model environment, and run the same command. The export tag is read automatically from the YAML and is listed below for reference.

| Model | CONFIG | RBENCH_EXPORT_NAME |
|---|---|---|
| Wan2.2 I2V A14B | `examples/rbench/wan2.2-a14b.yaml` | `Wan2.2-A14B` |
| Cosmos 3 Super | `examples/rbench/cosmos3-super.yaml` | `Cosmos3-Super-I2V` |
| Cosmos 3 Nano | `examples/rbench/cosmos3-nano.yaml` | `Cosmos3-Nano-I2V` |
| Cosmos 3 Edge | `examples/rbench/cosmos3-edge.yaml` | `Cosmos3-Edge-I2V` |
| MiniMax H3 FL2VA | `examples/rbench/minimax-h3.yaml` | `MiniMax-H3` |
| LingBot World 2.0 Causal Fast | `examples/rbench/lingbot-v2.yaml` | `LingBot-World-2` |
| Seedance 2.5 | `examples/rbench/seedance2.5.yaml` | `Seedance-2-5` |
| Muse Video | `examples/rbench/muse-video.yaml` | `Muse-Video-5s` |
| VPP2 Stage-1 | `examples/rbench/vpp2-stage1.yaml` | `VPP2-Stage1-49f` |

```bash
# Example using Wan; substitute CONFIG from the table above for other models.
CONFIG=examples/rbench/wan2.2-a14b.yaml
python examples/rbench/run_full.py "$CONFIG" --setup --preflight
```

The unified runner reads the data path, prompt setting, and export name from the model YAML, so you do not need to set `RBENCH_VIDEOS`, `RBENCH_QWEN_RESULTS`, or `RBENCH_MOTION_RESULTS` manually. Each model writes to its own output directory, and rerunning with the same config and output directory reuses completed records. See [Per-Model Generation Configurations](#per-model-generation-configurations) for full model parameters.

### Staged Execution & Scoring Pre-Generated Videos (Advanced)

The registered IDs below are stage entry points of the same RBench pipeline, intended for decoupled generation, multi-host scoring, or reusing historical outputs. The unified command orchestrates them internally, so typical users do not invoke them individually.

| Registered ID | Function | Completeness Requirement |
|---|---|---|
| `rbench-i2v` | Generate and export videos | All 650 inputs |
| `rbench-qwen-local` | 5 task scores and 3 Qwen embodiment metrics per embodiment | Complete task group (50) / embodiment group (100) |
| `rbench-motion-local` | Motion amplitude and smoothness across 4 embodiments | Complete embodiment group (100) |
| `rbench-qwen-combined` | Combine Qwen and motion results to compute penalized embodiment scores and 9-category average | All 9 groups from the same 650 videos |

```bash
export RBENCH_VIDEOS=/absolute/path/to/generation-run/official/rbench/manifest.json
# Keep RBENCH_EXPORT_NAME aligned with the chosen model in the table above.
export RBENCH_SCORE_OUTPUT_DIR=/absolute/path/to/outputs/rbench-score-$RBENCH_EXPORT_NAME
# Set judge and motion checkpoint/env variables per the Environment section above:
# RBENCH_JUDGE_MODEL, RBENCH_VLM_ENV, RBENCH_MOTION_CHECKPOINTS, RBENCH_MOTION_ENV
worldaakit suite plan --config examples/rbench/rbench-scoring.yaml
worldaakit suite setup --config examples/rbench/rbench-scoring.yaml
worldaakit suite doctor --config examples/rbench/rbench-scoring.yaml
worldaakit suite run --config examples/rbench/rbench-scoring.yaml --preflight
# Point to official/rbench from the two run directories produced above:
export RBENCH_QWEN_RESULTS=/absolute/path/to/qwen-run/official/rbench
export RBENCH_MOTION_RESULTS=/absolute/path/to/motion-run/official/rbench
worldaakit suite setup --config examples/rbench/rbench-combined.yaml
worldaakit suite run --config examples/rbench/rbench-combined.yaml --preflight
```

The scoring suite uses `recorded-i2v` to verify prompts and initial images of pre-generated videos, and Qwen and motion run in isolated environments in suite order. When reusing outputs from the original generator with identical parameters, you can also use `--score-from` per [Phased Evaluation](../phased-evaluation.md). `rbench-qwen-combined` requires all 9 groups and ingests scored tables via `results_sources` without re-generating or re-invoking judges. Scoring entry points do not accept `limit` or `--test`.

## Judge Inputs and Scoring

Scoring scripts and prompts come from `eval/5_tasks/*.py` and `eval/4_embodiments/{1,2,3}_*.py` in the pinned ReVidgen checkout. The framework reuses those scripts' prompt, generation, and parsing functions directly, replacing only the model-loading binding so Qwen is loaded once and reused. Videos are aliased as `0001.mp4`, etc. in official prompt order and mapped back to case IDs after scoring.

Qwen receives **frame-grid images and scoring prompts** via image input. Each task uniformly samples up to 16 frames before composing the grid: 3 frames for `spatial_relationship` and 6 frames for the other four tasks. For embodiments, stability uses the first and last 2 frames, while physical plausibility and task consistency use 6 frames. The historical single-round pipeline calls the same upstream functions, and exact handling is defined by the pinned scripts.

| Metric | Calculation / Denominator |
|---|---|
| Per-task `*_qwen_score` | Mean of `(s - 1) / 4` over 50 raw 1–5 scores |
| `all_tasks_qwen_score` | Mean of normalized scores across all 250 task samples |
| 3 embodiment Qwen metrics | RSS (Subject Stability) 1–15, PSS (Physical Plausibility) and TAC (Task Consistency) 1–5, reported as raw-score means over 100 samples per group |
| Motion | GroundingDINO/SAM locates the robot, CoTracker computes `perceptible_amplitude_robotic_manipulator`, and Q-Align computes `motion_smoothness_score`, averaged over 100 samples per embodiment |
| Embodiment final score | Official script normalizes RSS as `(s - 1) / 14` and PSS/TAC as `(s - 1) / 4`, with `TC = (PSS + TAC) / 2` and `VQ = max(0, 0.8 × RSS + 0.2 × MS - P(MA) - C)`. The embodiment score is the equal-weight mean of group-mean `TC` and `VQ` from the upstream table |
| 9-category average | `(sum of 5 task scores + sum of 4 embodiment final scores) / 9` (equal weight across all 9 categories) |

Amplitude penalty `P(a)`: `0.1 - a + 0.1` for `a < 0.05`, `0.1 - a` for `0.05 <= a < 0.1`, and `0` otherwise. Consistency penalty `C`: maps B/C/D/E stability sub-grades to 0.2/0.4/0.6/0.8, averaging robot and object penalties when both are non-zero and otherwise using the robot penalty. Normalization, zero-amplitude threshold, sub-item parsing, and 3-decimal rounding follow `8_summarize_robot_results.py`, reading its `MEAN` row directly. MS stays in 0–1, while MA is produced by the upstream operator and validated as a finite non-negative number.

### Coverage, Missing Samples, and Resumption

Generation reports `coverage = generated_videos / 650`. Scoring entry points enforce group completeness: a single missing sample excludes the entire group and records it as excluded. `judged_videos` counts videos in completely scored groups, with full counts of `vlm_score_rows = 250 + 400×3 = 1450` and `400` motion records. `metadata.generation_coverage` records selected sample count, judged count, counts of refused/skipped/incomplete-group samples, and `excluded_samples`, using the selected sample count as denominator, whereas `metrics.coverage` on the generation entry point fixes the denominator at 650 (in `scorecard.json` and `result.json`). The 9-category average requires all 650 samples.

Predictions resume per case ID, and Qwen caches complete score tables under `.state/rbench/judge/`. Cache identity binds judge revision, token limit, seed, official prompts, scripts, and video hashes. Pass `--no-cache` to force re-scoring. `results_sources` accepts only tables with matching identity, no duplicates, no missing rows, and valid numeric values. Motion results additionally verify script, prompt, video, and output hashes recorded in `motion_evidence.json`. Incomplete Qwen tables are recomputed as a table, while motion currently reruns the script for each selected group.

## Results

Paths below are relative to the corresponding run unit directory under the suite output (printed by the CLI):

| Path | Contents |
|---|---|
| `artifacts/cases.jsonl`, `artifacts/predictions.jsonl` | Framework-recorded task inputs, predictions, and provenance |
| `official/rbench/manifest.json` | Case IDs, generation prompts, initial images, exported videos, and model provenance |
| `official/rbench/data/<export>/<group>/videos/<case_id>.mp4` | Exported videos in official directory layout |
| `official/rbench/results/5_tasks/<export>/<group>/qwen_local/results.csv` | Per-case scores and rationales for the 5 task groups |
| `official/rbench/results/4_embodiments/<export>/<group>/VQA/qwen_local/<metric>/results.csv` | Three Qwen embodiment metrics |
| `official/rbench/results/4_embodiments/<export>/<group>/motion/results.json` | Motion metrics |
| `official/rbench/judge_evidence.json`, `motion_evidence.json` | Judge/motion provenance and input hashes |
| `official/rbench/qwen_summary.json`, `motion_summary.json` | Stage summaries |
| `official/rbench/aggregation/`, `aggregation_evidence.json`, `full_summary.json` | Official normalization, penalties, 9-category aggregation, and evidence |
| `scorecard.json`, `result.json` | Framework metrics, coverage, exclusion records, and metadata |

## Per-Model Generation Configurations

The table below documents full-run generation parameters for each model. Durations are computed from actual container FPS. Every row uses detailed prompts (falling back to original when missing) and a single generation pass. Unrecorded fields are noted explicitly, and API requested sizes are distinguished from returned sizes.

| Model | Duration, Frames, FPS | Resolution / Area Setting | Steps / Guidance |
|---|---|---|---|
| Wan2.2 I2V A14B, 720p single-round | 81 frames / 16 FPS = 5.0625 s | `size=1280*720`, `max_area=921600`, rounded to first-frame aspect ratio | 40 / `[3.5,3.5]`, UniPC, shift 5 |
| Cosmos 3 Super, Nano, Edge official backend | 81 frames / 16 FPS = 5.0625 s | `resolution=480`, `aspect_ratio=16,9` (actual size follows native output) | 35 / 6.0 (prompt upsampling disabled) |
| MiniMax H3 | Requested 5 s (verified `dual_arm` samples are 124 frames / 24 FPS, ~5.175 s) | Verified `dual_arm` samples are 1024×768 (other aspect ratios probed from output) | Steps/guidance unrecorded in historical binding |
| LingBot World 2.0 Causal Fast | 80 frames / 16 FPS = 5 s | Verified `dual_arm` samples are 720×544 (other groups follow native aspect ratio) | Steps/guidance unrecorded in historical binding |
| Seedance 2.5 | Requested 5 s (646/650 completed) | No fixed uniform size requested (returned size/FPS probed per video) | Steps/guidance not exposed by service |
| Muse Video | Five seconds requested; first five seconds scored | Request `1280x720`; returned dimensions vary | API defaults; concurrency 10 |
| VPP2 Stage-1 | 49 frames / 6 FPS = 8.1667 s (native prediction horizon) | `max_area=99841`, official resize | 30 / 4, sigma shift 3 |

All three Cosmos configs explicitly set 35 steps and guidance 6.0, and the VPP2 RBench config sets seed 42 while other examples use adapter-default seeds. The VPP2 checkpoint is `vpp2-video-stage1-49f.pth` (SHA-256 `7c39effb224318c24584b07c866f465d1d6e080cf79fbc812aba5f3388e08f9f`) with source commit `a103a1e1784d3e45014549a82238894d3ed85959`, using the [Stage-1 generation config](../../../examples/rbench/vpp2-stage1.yaml) through the same unified entry point as every other model.

### Full-Run Verification

After a full run finishes, read the headline score from `metrics.leaderboard_nine_category_avg` in `rbench-full.json` (or in `official/rbench/full_summary.json` of the combined run unit), multiplying by 100 for percentage form. When checking results, confirm 650 videos, 1,450 Qwen records, 400 motion records, all 9 category scores, and actual valid-sample coverage.

### Muse Video

Install FFmpeg with the `libx264` encoder in the main environment and set `MUSE_VIDEO_BASE_URL` and `MUSE_VIDEO_API_KEY`. The full model configuration requests five seconds at `1280x720`, with concurrency 10:

```bash
python examples/rbench/run_full.py examples/rbench/muse-video.yaml \
  --setup --preflight --first-five-seconds
```

Original videos are retained. Five-second returns are scored directly; ten-second returns are trimmed to their first five seconds at the original frame rate using lossless H.264 and fully decoded for validation. The prepared manifest and original/evaluation SHA256 hashes are saved under `evaluation/prepared-videos/`. The historical 650-video run used 632 native five-second returns and 18 trimmed returns.

### Aggregate available-sample scores

The historical Seedance run includes 646 videos and excludes `multi-entity_collaboration_0046`, `quad_0081`, `humanoid_0001`, and `humanoid_0094`. Each category is averaged over its available samples; the nine category scores are then averaged equally. Run the following with pandas and numpy installed and the pinned ReVidgen source:

```bash
python examples/rbench/aggregate_available.py \
  --data "$RBENCH_DATA" --repo "$REVIDGEN" \
  --manifest /absolute/path/to/subset_manifest.json \
  --summary /absolute/path/to/qwen_available_summary.json \
  --motion /absolute/path/to/motion-available \
  --output /absolute/path/to/combined-available
```

The subset manifest contains `included` (`case_id`, `group`, in official order), `excluded` (case IDs), and `denominator`. Together they partition the 650 official inputs. The Qwen summary contains `model` (export label), `denominator`, `excluded_cases`, and `score_sources`: task group names or `<group>/<metric>` map to CSV `path` and `sha256`. Task metrics use their group name. Embodiments use the three Qwen metric names; stability CSV names use the available-sample aliases `0001.jpeg`, etc.

Each motion group has `motion/results.json` and `motion_evidence.json`, recording `upstream_commit`, `count`, `source_manifest_sha256`, and `motion_results_sha256`. Motion row indices retain the original official prompt positions. The tool validates the recorded identities, invokes the pinned official embodiment summarizer, and recalculates task means from CSVs. `partial_full_summary.json` records the denominator, coverage, excluded cases, category scores and `available_nine_category_avg`. This command aggregates existing scored samples; use the unified entry above to generate and score 650 inputs.
