# RoboTwin 2.0

**T4 Action, Planning & Utility** · `robotwin2` · Native pinned bimanual robot evaluation

Run all commands from the repository root. Complete [Common Setup](README.md#common-setup) first.

## Protocols

`robotwin2` is a single benchmark ID that accepts two protocols while sharing tasks, pinned initial states, and scoring. Run records explicitly log the bound protocol.

| Protocol | Model Receives | Model Returns | Implementing Models |
|---|---|---|---|
| `robot.robotwin.joint` | Head, left-wrist, and right-wrist cameras, 14D joint state, bimanual end-effector poses (xyz and xyzw quaternion) and gripper openings, instruction | 14D absolute joint positions: 6 joints + gripper per arm | `pi05`, `vpp2`, `internw0-delta`, `cosmos3-edge-policy`, `cosmos3-nano-policy`, `cosmos3-super-policy` |
| `robot.robotwin.eef` | Same as above | 16D absolute end-effector poses: position, xyzw quaternion, and gripper per arm | `openwam-alpha-robotwin` |

Both protocols share identical observations and differ in which command space the environment executes, so they are modeled as two distinct protocols. Conversions from native model outputs are handled on the model side—for example, OpenWAM natively outputs 6D rotations and converts them to quaternions inside its adapter to implement `robot.robotwin.eef`.

## Data Download

```bash
hf download TianxingChen/RoboTwin2.0 background_texture.zip embodiments.zip objects.zip --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/robotwin/assets"
```

Unpack the three asset archives:

```bash
for part in background_texture embodiments objects; do
  unzip "$WORLDAAKIT_DATA/robotwin/assets/$part.zip" -d "$WORLDAAKIT_DATA/robotwin/assets"
done
```

Verify that `assets/{background_texture,embodiments,objects}` exist. Pinned source code is fetched automatically by `setup`.

## Environment Setup

Simulation uses `worldaakit-robotwin2` ([pinned RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4), SAPIEN, cuRobo). Prepare the policy environment according to your model:

| Model | Environment | Installation |
|---|---|---|
| `pi05` | `worldaakit-lerobot-pi05` | PyTorch π0.5 implementation from pinned [LeRobot](https://github.com/huggingface/lerobot/tree/e0d50211ef236143ae867228662b7dfaba554f02) |
| `openwam-alpha-robotwin` | `worldaakit-openwam` | [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/1204dde1b9e9c232131fc99a3f2c6b78330e7f64#installation) |
| `vpp2` | `worldaakit-vpp2` | [Pinned VPP2](https://github.com/roboterax/video-prediction-policy-2/tree/ed398648fac3a0d7fb1e1eb9179db9d71cf326de) |
| `internw0-delta` | `worldaakit-internw0-delta` | [Pinned InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta/tree/90801baa3bdc7829c1e4989edfe3d0fb2410ea6a) |

Install `-e .` into each environment using its own Python interpreter. Pinned package lists for the simulation and policy environments are in [`environments/robotics`](../../../environments/robotics/README.md).

## Model Downloads

π0.5 uses a LeRobot checkpoint fine-tuned on RoboTwin data, passed via `checkpoint`. It also requires a PaliGemma tokenizer directory (`tokenizer.json`, `tokenizer.model`, etc.), passed via `tokenizer`:

```bash
hf download SidneyXie/pi05_robotwin --revision e49e2ab6c11f07511573b67261bd129e88d0a416 \
  --local-dir "$WORLDAAKIT_MODELS/SidneyXie/pi05_robotwin"
```

OpenWAM:

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full --revision 04b96af53eeeb111c64631f822efcbb82f4b186e \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full"
```

InternW0-Δ uses the official Clean2Random checkpoint (trained on clean demonstrations), plus RynnBrain1.1-2B and the backbone root directory (see [LIBERO instructions](libero.md#vpp2-and-internw0-delta)):

```bash
hf download InternRobotics/InternW0-Delta-RoboTwin --revision ee034358829ac834a82bf5ef6a61a67d9c2211bc \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-RoboTwin"
```

VPP2 has no officially released RoboTwin weights. For `vpp2`, `checkpoint` must point to a self-trained exported bundle (`action.pt`, `video.pt`, `dataset_stats.json`, `manifest.json`, format `vpp2-robotwin-bundle-v1`), and `wan` points to `checkpoints/Wan2.1-I2V-14B-480P` from the VPP2 release.

## Minimal Examples

Run one task and one episode with OpenWAM:

```bash
args=(
  --model openwam-alpha-robotwin --benchmark robotwin2
  --model-option checkpoint="$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full"
  --benchmark-option 'tasks=["adjust_bottle"]'
  --benchmark-option episodes=1
  --benchmark-option task_config=demo_randomized
  --benchmark-option seed=0
  --output-dir outputs/robotwin2-minimal
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

For π0.5, first point `PALIGEMMA_TOKENIZER` to the tokenizer directory:

```bash
args=(
  --model pi05 --benchmark robotwin2
  --model-option checkpoint="$WORLDAAKIT_MODELS/SidneyXie/pi05_robotwin"
  --model-option tokenizer="$PALIGEMMA_TOKENIZER"
  --benchmark-option 'tasks=["adjust_bottle"]'
  --benchmark-option episodes=1
  --benchmark-option task_config=demo_randomized
  --benchmark-option seed=0
  --output-dir outputs/robotwin2-pi05-minimal
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

The only shared protocol between `pi05` and `robotwin2` is `robot.robotwin.joint`, so the framework selects the LeRobot backend and environment automatically. First-time inference compiles kernels and takes noticeably longer.

`task_config` must be either `demo_clean` or `demo_randomized`. Full evaluation uses pinned expert-feasible initial states, native success adjudication, and the full denominator. See [Evaluation Profiles](../robotics.md#robotwin-and-robodojo).

## Reproducing Reported Scores

Each preset corresponds to a full-scale configuration under `examples/robotwin2/`: RoboTwin `0aeea2d`, assets `TianxingChen/RoboTwin2.0` `9dc9299`, 50 tasks × 100 pinned `demo_randomized` episodes each, seed 0, unseen instructions (`tasks` unset). Checkpoint paths use `${WORLDAAKIT_MODELS}/...`, and configs omit `environment` and rely on default conda environment names (see [Environment Setup](#environment-setup) above). Adjust GPU placement for your machine.
Episode-level resume (`episode_cache_dir`) requires a [Download Receipt](libero.md#download-receipts) inside the checkpoint directory.

```bash
worldaakit suite plan --config examples/robotwin2/openwam_robotwin2_full.yaml
worldaakit suite setup --config examples/robotwin2/openwam_robotwin2_full.yaml
worldaakit suite run --config examples/robotwin2/openwam_robotwin2_full.yaml --preflight
```

| Score Group | Config | Checkpoint |
|---|---|---|
| `openwam_alpha_full` | [openwam_robotwin2_full.yaml](../../../examples/robotwin2/openwam_robotwin2_full.yaml) | [OpenWAM-Alpha-Sim-RoboTwin-Full](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) `04b96af` |
| `openwam_alpha_clean2random` | [openwam_robotwin2_clean2random.yaml](../../../examples/robotwin2/openwam_robotwin2_clean2random.yaml) | [OpenWAM-Alpha-Sim-RoboTwin-Clean2Random](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random) `9bb9668`, `checkpoint_step_10740.safetensors` |
| `internw0_delta` | [internw0_delta_robotwin2.yaml](../../../examples/robotwin2/internw0_delta_robotwin2.yaml) | [InternW0-Delta-RoboTwin](https://huggingface.co/InternRobotics/InternW0-Delta-RoboTwin) `ee03435` |
| `vpp2` | [vpp2_robotwin2.yaml](../../../examples/robotwin2/vpp2_robotwin2.yaml) | Self-trained weights (not yet published; placeholder path; also requires `checkpoints/Wan2.1-I2V-14B-480P` from the VPP2 release) |
| `pi05` | [pi05_robotwin2.yaml](../../../examples/robotwin2/pi05_robotwin2.yaml) | Self-trained weights (not yet published; placeholder path; also requires PaliGemma tokenizer, `PALIGEMMA_TOKENIZER`) |
| `cosmos3_edge_selftrained_step9159` | [cosmos3_edge_robotwin2.yaml](../../../examples/robotwin2/cosmos3_edge_robotwin2.yaml) | Self-trained weights (not yet published; placeholder path) |
| `cosmos3_super_selftrained_step9159` | [cosmos3_super_robotwin2.yaml](../../../examples/robotwin2/cosmos3_super_robotwin2.yaml) | Self-trained weights (not yet published; placeholder path) |
| `cosmos3_nano_selftrained_step9159` | [cosmos3_nano_robotwin2.yaml](../../../examples/robotwin2/cosmos3_nano_robotwin2.yaml) | Self-trained weights (not yet published; placeholder path) |

All self-trained models were trained on the official RoboTwin 2.0 clean demonstrations (50 tasks × 50 episodes = 2,500 episodes, LeRobot format, absolute 14D joint actions) with global batch size 256:

| Model | Training Setup |
|---|---|
| π0.5 | LeRobot `pi05`, initialized from `pi05_base`, 10,000 updates, cosine decay to 1% of peak learning rate |
| VPP2 | Initialized from VPP2 RoboDojo video weights, 10,000 updates, 500-step warm-up followed by cosine decay to 1% |
| Cosmos 3 Edge / Super | Direct fine-tuning of generation backbone and action module via cosmos-framework `f44bc47`, linear schedule with 500-step warm-up (10,000-step horizon), evaluated using non-EMA weights at update 9,159 |
| Cosmos 3 Nano | Trained with FluxVLA, 500-step warm-up followed by linear decay (10,000-step horizon), evaluated at update 9,159 |

`${WORLDAAKIT_MODELS}/selftrained/<name>/` in the configs is a placeholder path, and download links will be added when the weights are released. The files each `binding` directory must contain are listed under [Cosmos 3 Action Policies](../robotics.md#cosmos-3-action-policies). Cosmos 3 Edge and Super also require cosmos-framework `f44bc47` source code, and Nano requires FluxVLA `cd9206a` source code (with a patch that lazily imports optional dependencies). Both are fetched by `setup`, and `framework_source` / `flux_source` can point to local source trees instead. Super runs across two GPUs.

### Runtime Options

- `curobo_overlay`: When the pinned cuRobo build lacks compiled kernels for your GPU architecture, point this to a cuRobo build compiled for that architecture (containing `build-manifest.json`). It is prepended to the simulator process's `PYTHONPATH` and the manifest hash is recorded in results without altering tasks or adjudication.
- `rollout_chunk_size: 1`: Runs one episode per simulator process, enabling per-episode resume together with `episode_cache_dir`.
- `lanes`: Each lane defines one simulation slot, where `gpu` is the simulator GPU and `model.gpus` is the model GPU (write `"0,1"` for two-GPU models). Add lanes to run multiple tasks in parallel.
