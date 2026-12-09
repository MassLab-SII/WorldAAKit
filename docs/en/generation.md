# Image & Video Generation Evaluation

This page documents video generation configurations grouped by generative interface. For WorldAA task categories, see the [Benchmark Guides](benchmarks/README.md#browse-by-track).

Video generation benchmarks read raw datasets under `$WORLDAAKIT_DATA` and invoke bundled official scoring implementations (versions and licenses are recorded in `THIRD-PARTY-NOTICES.md`). Judges are owned by each benchmark's backend (configured under `benchmark.options.judge`, as detailed in [Adding a Benchmark](adding-a-benchmark.md#judges)): checkpoints default to `$WORLDAAKIT_MODELS` and are loaded only inside the judge's isolated environment—registration and orchestration never load weights. For default asset locations, see the [Built-in Catalog](catalog.md).

| Benchmark | Protocol | Full Size | `--test` |
|---|---|---|---|
| `worldmodelbench-t2v` / `-i2v` | T2V / First-frame I2V | 350 each | 8 each |
| `phyground` | First-frame I2V | 250 | 8 |
| `vbench2` | T2V, 18 dimensions | Official prompts: standard dimensions 1× for API (1,420 total) or 3× for local (3,860 total), and Diversity 20× in both cases | 37 (1 prompt per standard 17 dimensions + first Diversity group of 20) |
| `physics-iq-verified` / `-original` | I2V | 198 take-1 prompts | 8 |

```bash
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
worldaakit suite plan   --config "$CONFIG" --test
worldaakit suite setup  --config "$CONFIG" --test
worldaakit suite run    --config "$CONFIG" --test --preflight
worldaakit suite run    --config "$CONFIG" --preflight        # Full evaluation
```

`--test` preserves generation parameters and dataset integrity checks, reducing only the number of samples processed. WorldModelBench and PhyGround still require their full manifests.
For splitting API generation and GPU scoring across machines, see [Phased Evaluation](phased-evaluation.md).

## Data and Judges

| Benchmark | Data under `$WORLDAAKIT_DATA` | Default Judge & Assets |
|---|---|---|
| WorldModelBench | `worldmodelbench/worldmodelbench.json` and referenced first frames | `vila-ewm-qwen2-1.5b` (VILA-EWM: `llm`, `vision_tower`, `mm_projector`), environment `worldaakit-worldmodelbench` |
| PhyGround | `phyground/prompts/phyground.json`, `first_images/` | `phyjudge-9b` (Qwen3.5-9B + PhyJudge-9B LoRA, FFmpeg transcoding, vLLM inference). Reuses core environment by default—see [PhyGround Environment](benchmarks/phyground.md#environment) |
| VBench2 | `vbench2/VBench2_full_info.json` and [full prompts directory](benchmarks/vbench2.md#data) | See table below (instrumentation embedded in official scoring code), isolated LLaVA-NeXT environment |
| Physics-IQ | `physics-iq/physics-IQ-benchmark-verified/`, `physics-iq/physics-IQ-benchmark/` | No judge model (uses FFmpeg/ffprobe in environment `worldaakit-physics-iq`) |

Judges are swapped or configured through the benchmark option `judge`: `judge: {model: vila-ewm-qwen2-1.5b, options: {checkpoint: ..., environment: ..., gpus: ...}}`, or `judge: {model: openai-chat, options: {model: gpt-5}}` for API backends supported by the benchmark. Multiple benchmarks can share a judge configuration via YAML anchors. Switching judges can reuse existing predictions for re-scoring. WorldModelBench uses VILA's `llava` package while VBench2 uses LLaVA-NeXT's package of the same name, so they must live in separate environments. See [Model & Judge Environments](environments.md) for setup instructions. `doctor` verifies weight shards, tokenizers, detector operators, and scorer imports inside the scoring and judge environments without downloading or substituting missing assets.

Assets required by VBench2's 18 dimensions:

| Purpose | Assets |
|---|---|
| Content & Complex Reasoning | LLaVA-Video-7B-Qwen2, SigLIP, Qwen2.5-7B-Instruct, `decord`, and `scenedetect` |
| Camera & Multi-View | CoTracker2, RAFT |
| Human Identity | ArcFace, RetinaFace, and working Torchvision NMS |
| Human Anatomy | CLIP, YOLO-World and detectors, LVIS 0.5.3, and MMCV NMS |
| Instance Preservation | Official LoRA, Qwen2.5-VL-3B-Instruct (with adjacent `adapter_config.json`), MS-Swift, PyAV, and FFmpeg/libx264 |
| Diversity | VGG19 checkpoint |

## Scoring Conventions

- **WorldModelBench**: `total` (0–10) = `instruction_following` (0–3) + `common_sense.total` (two 0–1 sub-items) + `physics_adherence.total` (five 0–1 sub-items), with sub-items averaged per video first.
- **PhyGround**: `overall` (1–5) = 0.5 × general + 0.5 × physics. `general` is the mean of SA, PTV, and Persistence, while `physics` is the mean over all valid "video × law" scores (876 pairs after excluding `66RC-JlGagg_37_0to136/inertia`). Official `not_observed` labels are excluded from the mean. Unparseable judge replies are retried up to three times with different seeds per official practice and fail explicitly if parsing still fails. Before startup, `phyjudge-9b` merges the base model and LoRA on CPU into the writable cache specified by `merged` (~18 GB on first run), shared safely across replicas via file locking. Automated PhyJudge scores are not equivalent to the paper's human leaderboard.
- **VBench2**: The 18 dimensions are first aggregated into five top-level categories and then equally weighted into `Total_Score` (0–1). A full total score is emitted only when all dimensions are valid—missing dimensions are never zero-filled. Diversity requires equal frame counts within a group: variable-length videos are uniformly sampled across their full duration to match the shortest frame count in the group and logged under `metadata.diversity_temporal_alignment` (a compatibility extension, not official preprocessing). If any sample in a group is excluded, the entire group is omitted from Diversity scoring.
- **Physics-IQ**: The scorer is pinned to `google-deepmind/physics-IQ-benchmark@d3f3de16`, with description CSVs bundled in the package (Verified supports `prompt_setting: bpp|op|frozen_expanded`). Scoring inputs take the first 5 seconds at native FPS per official rules: longer outputs produce a separate trimmed scoring copy, exact 5-second outputs are reused directly, and outputs shorter than 5 seconds fail explicitly (recorded as `first5seconds`). Verified I2V generates 198 videos per run using only take-1 inputs from the description table. Real reference videos are read solely by the scorer and never passed to the model. `bpp` selects the bundled best-practice prompts and does not invoke an LLM for prompt expansion. `frozen_expanded` loads a fixed JSON keyed by sample name and verifies `prompt_sha256`, and optional negative prompts are forwarded via generic generation parameters. Prompt settings affect only generation requests, while scoring always uses the standard scenario table without modifying reference videos or scoring formulas. Verified scores read `final_score_view × 100`. Upstream recommends four independent runs reporting mean and standard deviation, whereas a single run reports only that single run's score. See the [Physics-IQ Guide](benchmarks/physics-iq.md) for data preparation and the [upstream Verified workflow](https://github.com/google-deepmind/physics-IQ-benchmark#physics-iq-verified-workflow) for protocol details.

When generation failures are explicitly excluded, `metadata.generation_coverage` records sample coverage along with counts and reasons for selected, scored, rejected, skipped, and incomplete-group samples.

## Deploying vLLM Judges

`phyjudge-9b` is served via vLLM: the judge model option `gpus` lists available GPUs, `gpus_per_worker` sets the tensor-parallel GPU count per replica (`gpus: "0,1,2,3,4,5,6,7"` with `gpus_per_worker: 2` launches four TP=2 data-parallel replicas), `concurrency` controls concurrent requests per replica, and `gpu_memory_utilization`, `tensor_parallel_size`, and `server_args` affect scheduling only without altering cache identity.

## Generative Models

Example configs explicitly declare model parameters (e.g., Wan2.2-5B: 121 frames, 24 FPS, 50 steps, CFG 5, flow-UniPC/shift 5). Model parameters override benchmark recommendations rather than forcing all models onto identical frame counts or FPS. Always report generation settings alongside scores.

- **Diffusers models** (`wan2.2-*`, `cosmos3-*`, `minimax-h3`): Checkpoints default to `$WORLDAAKIT_MODELS/<org>/<name>`, running in the core environment `worldaakit-core` (`worldaakit-cosmos3` for Cosmos3). Cosmos3 requires a Diffusers build supporting `Cosmos3OmniPipeline`, with the safety checker disabled by default (the toggle enters cache identity). MiniMax-H3 requires `MiniMaxH3ModularPipeline` and supports `gpus_per_worker: 2`.
- **Official backends**: `wan2.2-ti2v-5b-official` and `wan2.2-i2v-a14b-official` bundle pinned official generation code (`Wan-Video/Wan2.2@42bf4cfa`) and require official-format checkpoints plus FlashAttention. `cosmos3-*-official` invokes the `cosmos-framework` CLI (`repo` points to its source tree).
- **LingBot-World 2.0**: `lingbot-world-v2-14b-causal-pretrain` supports I2V only via a user-prepared upstream checkout (`repo`, see [LingBot-World 2.0](models/lingbot-world-v2.md)). `checkpoint` points to the native DiT and `assets_dir` provides T5, VAE, and tokenizer, running at 40 steps, CFG 5, 16 FPS, and 77 frames with `gpus_per_worker` configurable to 1/2/4/8 (intra-group FSDP + Ulysses).
- **VPP2 Stage-1** (`vpp2-stage1-49f`): Pinned official checkout (`repo`) supporting native 33- or 49-frame, 6 FPS video prediction. `checkpoint` points to the Stage-1 file and `wan_model_dir` provides the Wan2.1 I2V 14B 480P encoder/VAE. See the [RBench Guide](benchmarks/rbench.md) for VPP2 weights, environment, and full configs.
- **APIs**: `seedance2.5` (T2V/I2V, see [Seedance 2.5](models/seedance25.md)) and `minimax-h3-fl2va`, which connects to an existing persistent SGLang service (`base_url`).
- Any local model can be hosted on another machine via `worldaakit serve` and accessed from the evaluation host via `endpoint_url`. See [Remote Model Serving](serving.md).

Before running full evaluations, verify checkpoints, dependencies, and GPU VRAM—start with `--test` or a small subset to confirm the target environment.
