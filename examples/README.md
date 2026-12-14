# Example Configs

| WorldAA Track | Start Here |
|---|---|
| T1 World Understanding | [CV-Bench](cv-bench/cosmos3-edge.yaml) · [Other T1 configs](#t1-world-understanding) |
| T2 World Generation & Prediction | [WorldModelBench](worldmodelbench/) · [PhyGround](phyground/) · [VBench 2.0](vbench2/) · [Physics-IQ](physics-iq-verified/) |
| T3 Interactive World Response | [StEvo Generate & Score](stevo/stevo-wan2.2-qwen.yaml) · [WBench](wbench/) · [EWMBench](ewmbench/) · [DreamGen Bench](dreamgenbench/) · [WorldOlympiad Template](worldolympiad/template.yaml) · [RBench Generate & Score](rbench/README.md) · [World-in-World](world-in-world/README.md) |
| T4 Action, Planning & Utility | [VidMan (CALVIN)](vidman-calvin/) · [LIBERO](libero/) · [RoboTwin 2.0](robotwin2/) · [RoboDojo](robodojo/) |

See the multi-benchmark [Video Generation Suite](suites/generation-benchmarks.yaml) for running several video generation benchmarks together. After initial installation, use [Mock](mock/suite.yaml) for a self-check.

When generated videos are already available, StEvo provides a [scoring-only config](stevo/stevo-recorded-qwen.yaml) and [launch script](stevo/run.sh). RBench provides both [scoring-only](rbench/rbench-scoring.yaml) and [combined generate-and-score](rbench/rbench-combined.yaml) configs. For environment setup and launch commands for robotics policies, see [Minimal Runnable Examples](../docs/en/robotics.md#minimal-runnable-examples).

All suite examples consistently use the expanded `id` syntax:

```yaml
runs:
  - model:
      id: wan2.2-ti2v-5b
      endpoint: i2v
      options:
        checkpoint: /models/wan22
      parameters:
        seed: 42
    benchmark:
      id: worldmodelbench-i2v
      options:
        limit: 8
```

`model.id` selects the model adapter and `model.endpoint` selects its capability; omitting `endpoint` lets the framework match automatically. Model options and generation parameters go under `model.options` and `model.parameters`, respectively, while evaluation options go under `benchmark.options`. Entries in matrix `models` / `benchmarks` lists also use `id` objects. Benchmark judges are configured under `benchmark.options.judge`; for API models, `model.options.model` specifies the server-side model name.

## T2 World Generation & Prediction

T2 video generation configs are organized by benchmark in dedicated directories: [WorldModelBench](worldmodelbench/), [PhyGround](phyground/), [VBench2](vbench2/), and [Physics-IQ Verified](physics-iq-verified/). Relative paths in YAML are resolved relative to the directory containing the config file.

### Physics-IQ Verified Results & Prompts

Each model config uses the default prompt setting listed below. Frozen Expanded BPP uses fixed NVIDIA-published text; Base BPP uses the text bundled with the benchmark. No additional prompt expansion is performed at runtime.

| Model | Reported Score (%, single run) | Default Prompt | Config |
|---|---:|---|---|
| Cosmos3 Super Image2Video | 44.63 | Frozen Expanded BPP | [Super](physics-iq-verified/physics-iq-cosmos3-verified.yaml) |
| Cosmos3 Edge | 32.30 | Frozen Expanded BPP | [Edge](physics-iq-verified/physics-iq-cosmos3-edge-verified.yaml) |
| Cosmos3 Nano | 35.00 | Base BPP | [Nano](physics-iq-verified/physics-iq-cosmos3-nano-verified.yaml) |
| MiniMax H3 FL2VA | 40.07 | Base BPP | [MiniMax](physics-iq-verified/physics-iq-minimax-h3-verified.yaml) |
| Wan2.2 I2V A14B | 33.48 | Base BPP | [Wan](physics-iq-verified/physics-iq-verified.yaml) |
| LingBot-World 2.0 14B causal-fast | 28.37 | Base BPP | [LingBot](physics-iq-verified/physics-iq-lingbot-v2-verified.yaml) |
| Seedance 2.5 | 43.79 | Client-side Base BPP | [Seedance](physics-iq-verified/physics-iq-seedance2.5-verified.yaml) |

Scores are single-run reference values and may vary on reruns; Seedance's server-side behavior is determined by the API provider.

#### Selecting a Model and Running

Complete the [Data and Environment Setup](../docs/en/benchmarks/physics-iq.md) first. In the commands below, `PHYSICS_IQ_ENV` takes the absolute directory path of the scoring environment, and commands are executed in the primary environment.

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
export WORLDAAKIT_MODELS=/path/to/models
export PHYSICS_IQ_ENV=/path/to/physics-iq-environment
```

Cosmos models use a pinned revision of `cosmos-framework` (`cf5d68c00d97ccd2480a2320ed652b92dec63102`) along with the chosen weights, Wan2.2 VAE, and audio tokenizer; both source and weights must retain their version metadata.

```bash
export COSMOS3_REPO=/path/to/cosmos-framework
export COSMOS3_ENV=/path/to/cosmos-environment
export COSMOS_WAN_VAE_PATH=/path/to/Wan2.2_VAE.pth
export COSMOS_AVAE_DIR=/path/to/sound_tokenizer
export GENERATION_GPUS=0,1,2,3
bash examples/physics-iq-verified/run_cosmos3_super.sh
```

Each model has its own launch script and corresponding YAML config. Scripts default to looking up matching checkpoint directory names under `WORLDAAKIT_MODELS`; checkpoints stored elsewhere can be specified via the checkpoint override variables in the table below. The three Cosmos scripts share the environment variables above and automatically select their respective weights; Super and Edge automatically prepare and verify the expanded prompt texts, while Nano does not read expanded texts. Edge and Nano can run on a single GPU by setting `GENERATION_GPUS=0`. The download script pins the NVIDIA asset commit `c3e4354c96cc8c9c311babc93b51edc6fea43fb9` and SHA-256 checksums; existing files are verified without overwriting. Super and Edge share the same expanded positive prompt text, while negative prompt policies are fixed separately in each config. Nano uses Base BPP and requires no expanded prompt assets. All three retain the original 121-frame output and additionally export a 120-frame, 24 FPS scoring video with the conditioning first frame dropped, without altering motion speed. FFmpeg must support `libopenh264`; if needed, specify absolute paths via `VIDEO_FFMPEG` and `VIDEO_FFPROBE`.

Run the corresponding script from the repository root:

| Model | Launch Script (via `bash`) | Model Environment Variables | Optional Checkpoint Override |
|---|---|---|---|
| Cosmos3 Super I2V | [run_cosmos3_super.sh](physics-iq-verified/run_cosmos3_super.sh) | Cosmos env vars above | `COSMOS3_SUPER_CHECKPOINT` |
| Cosmos3 Edge | [run_cosmos3_edge.sh](physics-iq-verified/run_cosmos3_edge.sh) | Cosmos env vars above | `COSMOS3_EDGE_CHECKPOINT` |
| Cosmos3 Nano | [run_cosmos3_nano.sh](physics-iq-verified/run_cosmos3_nano.sh) | Cosmos env vars above | `COSMOS3_NANO_CHECKPOINT` |
| Wan2.2 | [run_wan22.sh](physics-iq-verified/run_wan22.sh) | `WAN22_ENV` | `WAN22_CHECKPOINT` |
| MiniMax H3 | [run_minimax_h3.sh](physics-iq-verified/run_minimax_h3.sh) | `MINIMAX_H3_ENV`, `MINIMAX_BASE_URL` (running SGLang 0.5.20 FL2VA service) | `MINIMAX_CHECKPOINT` |
| LingBot-World 2.0 | [run_lingbot_world_v2.sh](physics-iq-verified/run_lingbot_world_v2.sh) | `LINGBOT_REPO`, `LINGBOT_ENV`; requires 8 GPUs | `LINGBOT_CHECKPOINT` |
| Seedance 2.5 | [run_seedance25.sh](physics-iq-verified/run_seedance25.sh) | `SEEDANCE_BASE_URL`, `SEEDANCE_API_KEY`, `CONFIRM_PAID_GENERATION=1`; incurs API charges | No local weights |

All entrypoints sequentially execute the framework's `setup`, `doctor`, and `run`, scoring automatically after generation; keeping the output directory allows resuming. Do not wrap them with an outer `torchrun`. Each model writes results to its own directory, and config changes trigger cache re-matching. `prompt_setting: bpp` always selects Base BPP; `frozen_expanded` is required to read `prompt_file` and must also provide `prompt_sha256`. Assets are matched by full sample name independent of JSON ordering; missing entries, duplicates, or checksum failures halt execution.

### Other Video Generation Examples

The following configs use the local `wan2.2-ti2v-5b` (Diffusers backend), distributing both generation and scoring by sample across 8 GPUs. Each GPU loads an independent model replica and must be able to hold a single model; evaluation units execute sequentially.

| Config | Input / Evaluation Scope | `--test` Video Count |
|---|---|---:|
| [worldmodelbench.yaml](worldmodelbench/worldmodelbench_wan2.2-5b.yaml) | T2V and first-frame I2V, 350 samples each | 8 each, 16 total |
| [phyground.yaml](phyground/phyground_wan2.2-5b.yaml) | First-frame I2V, 250 samples | 8 |
| [vbench2.yaml](vbench2/vbench2_wan2.2-5b.yaml) | All 18 VBench 2.0 dimensions | 37 |

All model examples for VBench2 uniformly use the original English prompts. See [VBench 2.0](../docs/en/benchmarks/vbench2.md#data) for download and run commands.

### Preparation

Run commands from the repository root inside the primary environment `worldaakit-core`. Set up model and judge environments following [environments](../docs/en/environments.md) first, then export your actual environment names and weights root directory:

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
export WORLDAAKIT_MODELS=/path/to/worldaakit_models
export WAN22_ENV=worldaakit-core
export WORLDMODELBENCH_ENV=worldaakit-worldmodelbench
export PHYGROUND_ENV=worldaakit-core
export VBENCH2_ENV=worldaakit-llava
export GENERATION_GPUS=0,1,2,3,4,5,6,7
export JUDGE_GPU=0,1,2,3,4,5,6,7
```

`WORLDAAKIT_MODELS` should be an absolute path organized by org name / model name as referenced in the YAML configs; if existing assets reside elsewhere, update the corresponding paths directly. YAML supports `${VAR}` and `${VAR:-default}`; the latter falls back to the default when the variable is unset or empty. Variables without defaults must be set beforehand. Both `GENERATION_GPUS` and `JUDGE_GPU` are lists of GPU IDs.

Place data under `$WORLDAAKIT_DATA` in the layout below, or override `benchmark.options.data` in each config. Relative paths in YAML are resolved relative to the config file:

```text
$WORLDAAKIT_DATA/
├── worldmodelbench/
│   ├── worldmodelbench.json          # Full 350 records
│   └── ...                         # All images referenced by first_frame in the JSON
├── phyground/
│   ├── prompts/phyground.json       # Full 250 records
│   └── first_images/
└── vbench2/
    ├── VBench2_full_info.json
    └── prompts/
```

Scoring code is distributed with the package—no official repository checkouts are needed. Judges are configured under each benchmark's `options.judge`. PhyJudge's `merged` option points to a writable cache directory where the base model + LoRA are merged. VBench2's `anatomy_data_root` requires YOLO-World's `data/texts/` assets, and `instance_model_root` must also contain the `Qwen/Qwen2.5-VL-3B-Instruct` base weights.

### Checking and Running

Set `CONFIG` to any config from the table above. Check compatibility first, then prepare and verify dependencies, and finally run a small test subset. `setup` prepares runtime dependencies and locks the configuration; PhyGround merges judge weights on its first run, so reserve sufficient cache space.

```bash
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
worldaakit suite plan --config "$CONFIG" --test
worldaakit suite setup --config "$CONFIG" --test
worldaakit suite doctor --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight

# Full run: omit --test.
worldaakit suite run --config "$CONFIG" --preflight
```

Results are written to each YAML's `output_dir`, and interrupted runs can be resumed with the same config. `--test` adjusts sample selection only, keeping the model's frame count, resolution, and sampling steps intact. WorldModelBench and PhyGround test modes still require the full data manifest.

All three configs explicitly use Wan2.2-5B native inference parameters: 121 frames, 24 FPS, 50 steps, CFG 5, flow-UniPC / shift 5; T2V uses 1280×704, while I2V determines resolution from the first frame's aspect ratio and a 901120-pixel area budget. For other model configs and comparison conventions, see [Image & Video Generation](../docs/en/generation.md).

The VBench2 examples use the original prompts. For standard dimensions, Seedance 2.5 generates 1 video per prompt while local models generate 3 per prompt; Diversity generates 20 videos in all cases. `--test` takes 1 video from the first prompt for each of the 17 standard dimensions plus all 20 videos from the first prompt for Diversity, totaling 37 videos; do not truncate further with `limit: 8`. If official precondition filtering leaves a dimension unscored, incomplete category or total scores are omitted. Report the sampling configuration alongside scores.

### Switching to Seedance 2.5

The Seedance 2.5 examples for [PhyGround](phyground/phyground-seedance.yaml) and [WorldModelBench](worldmodelbench/worldmodelbench-seedance.yaml) set `model.options.concurrency: 5` on each generation entry. Supply API keys via `.env` or environment variables; see the [Seedance Guide](../docs/en/models/seedance25.md).

The commands below use PhyGround as an example.

```bash
CONFIG=examples/phyground/phyground-seedance.yaml
worldaakit suite plan --config "$CONFIG" --test --skip-score

# Paid generation tasks are submitted below; rerunning resumes safely without resubmitting accepted tasks.
worldaakit suite run --config "$CONFIG" --test --skip-score

# Once all generations finish, copy output_dir to a machine with judge GPUs, verify, and score.
worldaakit suite doctor --config "$CONFIG" --test --score-from outputs/phyground-seedance
worldaakit suite run --config "$CONFIG" --test --score-from outputs/phyground-seedance
```

Cap new tasks per run with the model option `max_new_tasks`. On the scoring machine, use a config with local judge paths; see [Phased Evaluation](../docs/en/phased-evaluation.md) for details.

### Physics-IQ Verified

[physics-iq-verified.yaml](physics-iq-verified/physics-iq-verified.yaml) evaluates Verified using the built-in Wan2.2-I2V-A14B official backend and built-in scorer. This directory collects all Verified YAMLs, launch scripts, and download scripts. Prepare the [Wan and Physics-IQ Environments](../docs/en/environments.md) and export:

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
export WAN22_CHECKPOINT=/path/to/Wan2.2-I2V-A14B
export WAN22_ENV=worldaakit-wan
export PHYSICS_IQ_ENV=worldaakit-physics-iq
export GENERATION_GPUS=0,1,2,3,4,5,6,7
```

The dataset directory is `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified/`, preserving the official `split-videos/` and `switch-frames/` structure. Description CSVs are bundled with the package, so there is no need to set `WAN22_REPO`, `PHYSICS_IQ_REPO`, or `PHYSICS_IQ_DESCRIPTIONS`. If assets are stored outside the default location, set the benchmark's `data` option explicitly in YAML.

You can run a single-sample check first with [physics-iq-verified-smoke.yaml](physics-iq-verified/physics-iq-verified-smoke.yaml) to verify generation and coverage recording; this config skips full official scoring and tags results as a subset. Formal comparisons should report full coverage along with the mean and standard deviation across multiple runs per [Image & Video Generation](../docs/en/generation.md#scoring-conventions).

## T1 World Understanding

All nine examples evaluate the full default split. Prepare the [model weights](../docs/en/benchmarks/README.md#edge-base-weights) and run from the `WorldAAKit/` root directory. Add `--test` to `suite run` for a small subset.

Each `cosmos3-edge.yaml` uses the `chat` endpoint and reads weights from `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge`. The default is data parallelism on GPUs 0–7 with one replica per GPU. For a single GPU, change `gpus` to `[0]`. Keep `environment: worldaakit-core` (or specify another inference environment) so the scheduler can launch workers.

The CV-Bench Edge example uses `benchmark-v2`. If your output directory contains predictions from an older prompt, use `--no-cache` on the first run after switching.

```bash
conda activate worldaakit-core
python -m pip install -e '.[hf]' 'transformers>=5.17.0'
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

| Benchmark | Cosmos3-Edge YAML |
|---|---|
| CLEVRER | [clevrer/cosmos3-edge.yaml](clevrer/cosmos3-edge.yaml) |
| CV-Bench | [cv-bench/cosmos3-edge.yaml](cv-bench/cosmos3-edge.yaml) |
| EmbSpatial-Bench | [embspatial-bench/cosmos3-edge.yaml](embspatial-bench/cosmos3-edge.yaml) |
| MMSI-Bench | [mmsi-bench/cosmos3-edge.yaml](mmsi-bench/cosmos3-edge.yaml) |
| PhysBench | [physbench/cosmos3-edge.yaml](physbench/cosmos3-edge.yaml) |
| PIO | [pio/cosmos3-edge.yaml](pio/cosmos3-edge.yaml) |
| Video-MME-v2 | [video-mme-v2/cosmos3-edge.yaml](video-mme-v2/cosmos3-edge.yaml) |
| VLABench Static Skill Sequence | [vlabench-static/cosmos3-edge.yaml](vlabench-static/cosmos3-edge.yaml) |
| VSI-Bench | [vsi-bench/cosmos3-edge.yaml](vsi-bench/cosmos3-edge.yaml) |

See the [Benchmarks Handbook](../docs/en/benchmarks/README.md) for each benchmark's data and scoring rules. For full details and sampling methodology across the nine T1 benchmarks, see [World Understanding](../docs/en/understanding.md#unified-proportional-subsets).
