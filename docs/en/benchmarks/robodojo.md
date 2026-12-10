# RoboDojo

**T4 Action, Planning & Utility** · `robodojo` · Closed-loop evaluation of robot policies or tool-enabled multimodal agents in Isaac Sim.

Run all commands from the repository root. Complete [Common Setup](README.md#common-setup) first.

## Protocols

`robodojo` is a single benchmark ID that accepts three protocols. All three tracks share the same task suite and success-rate metrics, and run records explicitly log the bound protocol.

| Protocol | Model Receives | Model Returns | Implementing Models |
|---|---|---|---|
| `robot.robodojo.joint` | Three cameras (head, left wrist, right wrist), bimanual state, and instruction for each environment slot | A chunk of bimanual joint actions per slot: 6 joints + gripper per arm | `pi05`, `internw0-delta`, `cosmos3-edge-policy`, `cosmos3-nano-policy`, `cosmos3-super-policy` |
| `robot.robodojo.eef` | Same as above | A chunk of bimanual end-effector actions per slot: position, wxyz quaternion, and gripper per arm | `openwam-alpha-robodojo`, `vpp2` |
| `chat[image, multi_image, interleaved, multi_turn, tools, usage]` | Multi-turn conversations and tool definitions emitted by the pinned RoboProbe scaffold | Next assistant message, optionally containing tool calls | `openai-chat` |

- **The control track is determined by the bound protocol.** Binding `robot.robodojo.joint` or `chat` uses the joint track, while binding `robot.robodojo.eef` uses the end-effector track. Setting `action_type` is no longer needed.
- **The `chat` scaffold is part of the benchmark rules.** RoboProbe's agent, tools, and planner belong to the benchmark, are verified against the supplied SHA-256 manifest, and are shared across all chat models.
- Chat models must support all six flags listed above to match. Local models such as `cosmos3-edge` and `hf-chat` do not declare `multi_turn`, `tools`, or `usage`, and must be accessed via `openai-chat` against a server that supports tool calling.
- `robodojo-roboprobe` is a legacy alias equivalent to `robodojo` bound to `chat`.
- **Per-step observations.** By default, each action request sends only the latest frame for each environment. Models with the endpoint constraint `observations: every_step` (`vpp2`, `internw0-delta`) update their history or memory after every executed action. In that mode, each call carries all observations since the previous request, with `steps` indicating the frame count per environment.

Scores are aggregated across five dimensions over 42 logical tasks and 2,100 episodes. See [Evaluation Profiles](../robotics.md#robotwin-and-robodojo).

## Data Download

```bash
hf download RoboDojo-Benchmark/RoboDojo --include "Assets/**" --repo-type dataset \
  --revision 1127bda94f172d757386945af3eb3a6754d1a4e6 --local-dir "$WORLDAAKIT_DATA/robodojo"
```

Keep `worldaakit_data/robodojo/Assets/`. Pinned tasks and source code are prepared by `setup`. Assets are pinned to revision `1127bda` to match the pinned RoboDojo release, and changing the asset revision constitutes a different evaluation. Official evaluation uses the seed-1 layout, so set `seed=1` when comparing against official scores.

## Environment Setup

Simulation uses `worldaakit-robodojo`: install Isaac Sim 5.1, the pinned IsaacLab/cuRobo submodules, and this repository following [pinned RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921). An RTX-capable GPU is required for rendering.
Pinned package lists for the simulation and policy environments are in [`environments/robotics`](../../../environments/robotics/README.md).
Set `accept_isaac_eula=true` only after accepting the Isaac Sim EULA. Flags in examples denote the operator's confirmation.

The simulation side uses RoboDojo's companion [XPolicyLab `5d0be14`](https://github.com/XPolicyLab/XPolicyLab/tree/5d0be1499634d3176258c8f2e31f5fe816497b0a).
Prepare the policy environment per model using packages from [pinned XPolicyLab `4a9e3af`](https://github.com/XPolicyLab/XPolicyLab/tree/4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e):

| Model | Environment | Package |
|---|---|---|
| `pi05` | `worldaakit-pi05-robodojo` | `policy/Pi_05` (OpenPI, JAX) |
| `openwam-alpha-robodojo` | `worldaakit-openwam-robodojo` | `policy/OpenWAM` |
| `vpp2` | `worldaakit-vpp2` | `policy/VPP2` |
| `internw0-delta` | `worldaakit-internw0-delta-robodojo` | `policy/InternW0_delta` |

RoboProbe additionally requires the pinned scaffold source and manifest. See [Agent Integration](../robotics.md#robotwin-and-robodojo).

## Model Downloads

π0.5 uses the community-released RoboDojo 10-task checkpoint (step 15000), passed via `checkpoint`:

```bash
hf download cjgogo/RoboDojo-pi05-checkpoints --revision c9d496dd7901f4d7bf9055fb88b41cb66aea3e36 \
  --include "checkpoints/sim-10task/15000/**" \
  --local-dir "$WORLDAAKIT_MODELS/cjgogo/RoboDojo-pi05-checkpoints"
```

The checkpoint directory must contain `params/` and `assets/arx_x5_sim/norm_stats.json`. Place the PaliGemma tokenizer (`big_vision/paligemma_tokenizer.model`) under the directory specified by `tokenizer_cache`. See [LIBERO Model Downloads](libero.md#model-downloads).

OpenWAM:

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboDojo --revision 2c1302294e3ba8319bbdb2c803b7a27de9292d03 \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
```

Official RoboDojo checkpoints for VPP2 and InternW0-Δ:

```bash
hf download Haodong082399/VPP2 --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include "checkpoints/joint2b_s100000/*" "checkpoints/Wan2.1-I2V-14B-480P/**" \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download InternRobotics/InternW0-Delta-RoboDojo --revision 4e705865a063ecc47a614c8810a3b2c65f16accb \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-RoboDojo"
```

For `vpp2`, `checkpoint` points to the release root directory. For `internw0-delta`, `checkpoint` points to the directory containing `robodojo.pt`, `wan` points to Wan2.2-TI2V-5B, and `vlm` points to RynnBrain1.1-2B (see [LIBERO instructions](libero.md#vpp2-and-internw0-delta) for download steps).
VPP2's package handles one environment per call, so set `num_envs=1` per its official release, whereas InternW0-Δ processes all active environments in a single call.

## Minimal Examples

### OpenWAM, End-Effector Track

One task, one episode:

```bash
args=(
  --model openwam-alpha-robodojo --benchmark robodojo
  --model-option checkpoint="$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
  --benchmark-option 'tasks=["stack_bowls"]'
  --benchmark-option episodes=1
  --benchmark-option seed=1
  --benchmark-option environment_config=arx_x5
  --benchmark-option num_envs=1
  --benchmark-option policy_gpu=0
  --benchmark-option simulator_gpu=1
  --benchmark-option accept_isaac_eula=true
  --output-dir outputs/robodojo-minimal
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

This assigns GPU 0 to the model and GPU 1 to the simulator. Adjust for your hardware. A single-task run is not equivalent to the full-suite five-dimension aggregate score.

### π0.5, Joint Track

Swap the model to `pi05` and pass its checkpoint:

```bash
args=(
  --model pi05 --benchmark robodojo
  --model-option checkpoint="$WORLDAAKIT_MODELS/cjgogo/RoboDojo-pi05-checkpoints/checkpoints/sim-10task/15000"
  --model-option tokenizer_cache="$WORLDAAKIT_MODELS/openpi-cache"
  --benchmark-option 'tasks=["stack_bowls"]'
  --benchmark-option episodes=1
  --benchmark-option seed=1
  --benchmark-option num_envs=1
  --benchmark-option policy_gpu=0
  --benchmark-option simulator_gpu=1
  --benchmark-option accept_isaac_eula=true
  --output-dir outputs/robodojo-pi05-minimal
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

`pi05` implements protocols for three environments, and shares only `robot.robodojo.joint` with `robodojo`, so the framework automatically selects the XPolicyLab inference backend and environment. For full-scale configs, see [Reproducing Reported Scores](#reproducing-reported-scores).

### Chat Models, RoboProbe Scaffold

For base weights, see [Common Downloads](README.md#edge-base-weights). Launch the server in the [Edge Chat Service Environment](README.md#edge-chat-service-environment) following the [NVIDIA Model Card](https://huggingface.co/nvidia/Cosmos3-Edge#vllm):

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge" \
  --served-model-name cosmos3-edge --host 127.0.0.1 --port 8000 --max-model-len 131072 \
  --limit-mm-per-prompt '{"image":128,"video":0}'
```

The server must support image inputs and structured tool calling. The command above launches only the base server. Configure the appropriate tool parser for your model and vLLM version and verify `tools`, `tool_choice=auto`, and structured `tool_calls`. No action SFT weights or external judge are required.

First set `ROBOPROBE_SOURCE` and `ROBOPROBE_MANIFEST` (pointing to your separately supplied RoboProbe checkout and its file SHA-256 manifest):

```bash
export EDGE_API_KEY=local
args=(
  --model openai-chat --benchmark robodojo
  --model-option base_url=http://127.0.0.1:8000/v1
  --model-option model=cosmos3-edge
  --model-option api_key_env=EDGE_API_KEY
  --benchmark-option 'tasks=["stack_bowls"]'
  --benchmark-option episodes=1
  --benchmark-option seed=1
  --benchmark-option accept_isaac_eula=true
  --benchmark-option roboprobe_source="$ROBOPROBE_SOURCE"
  --benchmark-option roboprobe_manifest="$ROBOPROBE_MANIFEST"
  --output-dir outputs/robodojo-roboprobe-edge
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

`openai-chat` implements both `chat` and `service.openai_chat_completions`, and shares only `chat` with `robodojo`. This track fixes one environment on the joint track. Results record both the chat model identity and the scaffold identity, and tool-calling behavior must still be verified against your target server.

## Reproducing Reported Scores

Each preset corresponds to a full-scale configuration under `examples/robodojo/`: RoboDojo `c3af1ac`, Hugging Face assets `1127bda`, official seed-1 layout, `arx_x5`, 42 logical tasks totaling 2,100 episodes (`tasks` unset). Checkpoint paths use `${WORLDAAKIT_MODELS}/...`, and configs omit `environment` and rely on default conda environment names (see [Environment Setup](#environment-setup) above). Adjust GPU placement for your machine.
Change `accept_isaac_eula` to `true` after accepting the Isaac Sim EULA. Episode-level resume requires a [Download Receipt](libero.md#download-receipts) inside the checkpoint directory.

```bash
worldaakit suite plan --config examples/robodojo/openwam_robodojo.yaml
worldaakit suite setup --config examples/robodojo/openwam_robodojo.yaml
worldaakit suite run --config examples/robodojo/openwam_robodojo.yaml --preflight
```

| Score Group | Config | Checkpoint |
|---|---|---|
| `pi05` | [pi05_robodojo.yaml](../../../examples/robodojo/pi05_robodojo.yaml) | `sim-10task/15000` from [cjgogo/RoboDojo-pi05-checkpoints](https://huggingface.co/cjgogo/RoboDojo-pi05-checkpoints) `c9d496d` |
| `openwam_alpha` | [openwam_robodojo.yaml](../../../examples/robodojo/openwam_robodojo.yaml) | [OpenWAM-Alpha-Sim-RoboDojo](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo) `2c13022` |
| `vpp2` | [vpp2_robodojo.yaml](../../../examples/robodojo/vpp2_robodojo.yaml) | [VPP2](https://huggingface.co/Haodong082399/VPP2) `04824dd` |
| `internw0_delta` | [internw0_delta_robodojo.yaml](../../../examples/robodojo/internw0_delta_robodojo.yaml) | [InternW0-Delta-RoboDojo](https://huggingface.co/InternRobotics/InternW0-Delta-RoboDojo) `4e70586`, Wan2.2-TI2V-5B, RynnBrain1.1-2B |
| `cosmos3_edge_robodojo_ft10000` | [cosmos3_edge_robodojo.yaml](../../../examples/robodojo/cosmos3_edge_robodojo.yaml) | Self-trained weights (not yet published; placeholder path) |
| `cosmos3_super_robodojo_ft10000` | [cosmos3_super_robodojo.yaml](../../../examples/robodojo/cosmos3_super_robodojo.yaml) | Self-trained weights (not yet published; placeholder path) |
| `cosmos3_nano_fluxvla_step10000` | [cosmos3_nano_robodojo_fluxvla.yaml](../../../examples/robodojo/cosmos3_nano_robodojo_fluxvla.yaml) | `cosmos3_nano_robodojo_full_finetune_bs2048` step 10000 from [limxdynamics/FluxVLAEngine](https://huggingface.co/limxdynamics/FluxVLAEngine) `1b24eb9` |
| `cosmos3_nano_selftrained_10000` | [cosmos3_nano_robodojo_selftrained.yaml](../../../examples/robodojo/cosmos3_nano_robodojo_selftrained.yaml) | Self-trained weights (not yet published; placeholder path) |

All three self-trained groups were trained on the official RoboDojo training set (Hugging Face `RoboDojo-Benchmark/RoboDojo` `63fcc04`, 35 tasks, 3,500 episodes, 25 Hz, absolute 14D joint actions):

| Model | Training Setup |
|---|---|
| Cosmos 3 Edge | Fine-tuned with FluxVLA, evaluated at update 10,000 |
| Cosmos 3 Super | Base checkpoint `nvidia/Cosmos3-Super` `f543c56`, direct fine-tuning of generation backbone and action module. Global batch size 256, 10,000 updates, AdamW lr 5e-5 (×5 on action module), 500-step warm-up followed by linear decay to 0. Evaluated using BF16 non-EMA weights |
| Cosmos 3 Nano | Trained with FluxVLA, global batch size 256, 10,000 updates, 500-step warm-up followed by linear decay |

`${WORLDAAKIT_MODELS}/selftrained/<name>/` in the configs is a placeholder path, and download links will be added when the weights are released. The files each `binding` directory must contain are listed under [Cosmos 3 Action Policies](../robotics.md#cosmos-3-action-policies). `setup` fetches model source trees automatically: the three FluxVLA groups use FluxVLA `cd9206a` (with a patch that lazily imports optional policies whose dependencies are not installed), and Super uses cosmos-framework `f44bc47`. Set `flux_source` or `framework_source` to use local source trees instead. Super runs across two GPUs.

Chat models use the RoboProbe scaffold (separately supplied checkout at `5230075`, configured via `ROBOPROBE_SOURCE` and `ROBOPROBE_MANIFEST`). See [Chat Models, RoboProbe Scaffold](#chat-models-roboprobe-scaffold):

| Score Group | Config | Model & Settings |
|---|---|---|
| `qwen38_27b_roboprobe_scored` | [openai_chat_robodojo.yaml](../../../examples/robodojo/openai_chat_robodojo.yaml) | Qwen3.8-27B, thinking enabled, reasoning effort medium (`extra_body` in config), `execution_profile: bounded_joint_path_v1`, 2,100 episodes |
| `deepseek_v4_1_flash`, `kimi`, `minimax_m3_1_flash` | Same as above | Hosted APIs, reasoning effort high, model option `request_profile` set to `deepseek`, `kimi`, `minimax` respectively (see [LIBERO Multimodal Chat Models](libero.md#multimodal-chat-models-chat-feedback-route) for request rewrites). First round of 10 layouts per task (`start_episode: 0`, `episodes: 10`, 420 episodes total) |

### Runtime Options

- `accept_isaac_eula`: Defaults to `false` in repository configs, causing `plan` to report `blocked`. Change to `true` after accepting the NVIDIA Isaac Sim EULA.
- `python_extras` (model option): When a policy environment lacks base framework dependencies (e.g., `msgpack_numpy`, `jsonschema`), point this to a directory populated via `pip install --target <dir>`. It is prepended to the model's `PYTHONPATH` without modifying the policy environment.
- `vulkan_compat`: In-process Khronos Profiles layer required for Isaac Sim 5.1 RTX rendering on NVIDIA R595 drivers, built via `build.sh` and `prepare.py` under `scripts/isaac51-rtx-compat/`. Scoped strictly to the simulator process and installs no drivers or system layers.
- `policy_gpu`, `simulator_gpu`: Assigns one GPU to the policy and one to the simulator. Cosmos 3 configs use `lanes` instead: `model.gpus` specifies policy GPUs (`"0,1"` for two-GPU policies), and the simulator runs on the GPU `simulator_gpu_offset` after the lane's `gpu`.
- `simulator_gpu_pool`: Fallback GPU pool if a simulator process loses its GPU. It changes placement only without affecting tasks, episodes, seeds, or scoring.
- `num_envs`: Number of parallel environments per simulator process. Keep as configured (`1` for VPP2, `10` for all others). `attempts` controls whole-task retry attempts after an abnormal native task exit.
