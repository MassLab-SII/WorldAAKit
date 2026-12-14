# LIBERO

**T4 Action, Planning & Utility** · Robotic manipulation success-rate evaluation. LIBERO is unified under a single benchmark ID `libero` (with transition alias `libero-unified`), supporting both OSC action policies and multi-image `chat` VLMs on one shared physics stack and scoring pipeline.

Run all commands from the repository root. Complete [Common Setup](README.md#common-setup) first.

## Protocols

At every step, the LIBERO environment executes a 7D end-effector delta via the robosuite `OSC_POSE` controller. LIBERO accepts three protocols:

| Protocol | Model Receives | Model Returns |
|---|---|---|
| `robot.libero.osc_pose` | Upright primary and wrist cameras (256 px), world-frame end-effector position and xyzw quaternion, two gripper finger positions, instruction | A chunk of 7D actions: position, axis-angle rotation, gripper (−1 open, +1 close) |
| `robot.libero.osc_pose_joints` | Same as `robot.libero.osc_pose`, plus 7 arm joint angles (rad) | Same as `robot.libero.osc_pose` |
| `chat` (`image`, `multi_image`, `interleaved`) | Dual camera images, measured state, previous command feedback, and budgets assembled by the benchmark's measured-feedback scaffold | JSON decision `{program, memory}`, compiled and executed by the benchmark's non-learned OSC pose servo |

Image resizing, rotation representation conversion, gripper encoding, and action chunk length are handled on the model side (for example, OpenWAM and Cosmos 3 convert rot6d to axis-angle inside their model adapters to implement `robot.libero.osc_pose`). General multi-image VLMs (`hf-chat`, `openai-chat`, etc.) participate directly through `chat` without needing separate LIBERO-specific model adapters.

Models implementing each protocol:

| Protocol | Model IDs |
|---|---|
| `robot.libero.osc_pose` | `pi05`, `openwam-alpha-libero`, `vpp2`, `cosmos3-edge-policy`, `cosmos3-nano-policy`, `cosmos3-super-policy` |
| `robot.libero.osc_pose_joints` | `internw0-delta` |
| `chat` | `hf-chat`, `openai-chat`, `cosmos3-edge`, `cosmos3-nano`, `cosmos3-super`, `hy-embodied-vlm-1.0-a3b` |

Refer to `worldaakit catalog matrix` as the authoritative source.

## Entry Point and Options

| Benchmark ID | Accepted Protocols | Default Evaluation Profile |
|---|---|---|
| `libero` (alias `libero-unified`) | `robot.libero.osc_pose`, `robot.libero.osc_pose_joints`, `chat` | Unified physics stack (LIBERO `8f1084e`), default `seed=0`, `wait_steps=5`, `max_steps=600`, OSC `replan_steps=5` |

- **Configurable hyperparameters**: Set `seed`, `wait_steps`, `max_steps`, `replan_steps` (OSC route only), `episodes` (`1..50`), and `tasks` (e.g., `libero_10/0`..`libero_10/9` for LIBERO-10) via benchmark options. Full canonical runs report `protocol_complete: true`, while full custom-hyperparameter runs report `configured_complete: true` and `protocol_complete: false`.
- `vpp2` and `internw0-delta` return 1 step per call and replan internally every 10 steps.
- `libero-unified-rot6d` and `libero-unified-rot6d-step` remain as transition aliases injecting `replan_steps=16` and `1`, respectively.

For full parameters, success-rate aggregation rules, and implementation notes, see [LIBERO Evaluation Profiles](../robotics.md#libero-evaluation-profiles).

## Data Download

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$WORLDAAKIT_DATA/libero-unified"
git -C "$WORLDAAKIT_DATA/libero-unified" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
```

`libero_root` defaults to `$WORLDAAKIT_DATA/libero-unified` and must contain `libero/libero/{assets,bddl_files,init_files}`. Training demonstrations are not required.

## Environment Setup

The simulator and the model each run in their own environment. LIBERO uses a single simulation environment, `worldaakit-libero-unified` (pinned physics stack, `assets_manifest`, `runtime_freeze`, `egl_manifest`, and `libero_config`). See [Unified LIBERO](../robotics.md#unified-libero).

The model environment is determined by the model: `pi05` uses `worldaakit-openpi`, OpenWAM uses `worldaakit-openwam`, and Cosmos 3 action policies use `worldaakit-cosmos3-libero`.
`vpp2` uses `worldaakit-vpp2`, installed from the [pinned VPP2 commit](https://github.com/roboterax/video-prediction-policy-2/tree/ed398648fac3a0d7fb1e1eb9179db9d71cf326de).
`internw0-delta` uses `worldaakit-internw0-delta`, installed from the [pinned InternW0-Delta commit](https://github.com/InternRobotics/InternW0-Delta/tree/90801baa3bdc7829c1e4989edfe3d0fb2410ea6a).
If either environment lacks base framework dependencies, set the `python_extras` option to a directory containing only those packages without modifying the original environment.
Pinned package lists for the simulation and policy environments are in [`environments/robotics`](../../../environments/robotics/README.md).
For complete dependencies and manifest formats, see [Minimal Runnable Examples](../robotics.md#minimal-runnable-examples) and [Unified LIBERO](../robotics.md#unified-libero).

### Model Environment for π0.5

When `pi05` binds `robot.libero.osc_pose`, it uses OpenPI's JAX implementation. The model side requires Python 3.11 and upstream's locked JAX CUDA 12 dependencies. The commands below require Git, `uv`, and network access to the upstream repository:

```bash
WORLDAAKIT_ROOT="$PWD"
git clone https://github.com/Physical-Intelligence/openpi.git openpi-runtime
(
  cd openpi-runtime
  git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
  GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11 --frozen --no-dev
  uv pip install --python .venv/bin/python -e "$WORLDAAKIT_ROOT"
)
export OPENPI_PYTHON="$WORLDAAKIT_ROOT/openpi-runtime/.venv/bin/python"
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda "$OPENPI_PYTHON" -c 'import jax; print(jax.devices())'
```

## Model Downloads

Different checkpoints of the same architecture share one model ID, and checkpoints are passed via options.

### π0.5

`pi05` uses the [official OpenPI checkpoint](https://github.com/Physical-Intelligence/openpi#pre-trained-models) `pi05_libero`, passed via the `checkpoint` option. Run in the configured model environment:

```bash
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
"$OPENPI_PYTHON" - <<'PY'
import os
from pathlib import Path
import gcsfs

root = Path(os.environ["WORLDAAKIT_MODELS"])
fs = gcsfs.GCSFileSystem(token="anon")
prefix = "openpi-assets/checkpoints/pi05_libero"
for obj in fs.find(prefix):
    dst = root / "pi05_libero" / Path(obj).relative_to(prefix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fs.get_file(obj, str(dst))
tokenizer = root / "openpi-cache/big_vision/paligemma_tokenizer.model"
tokenizer.parent.mkdir(parents=True, exist_ok=True)
fs.get_file("big_vision/paligemma_tokenizer.model", str(tokenizer))
PY
```

The checkpoint directory must contain `params/manifest.ocdbt` and `assets/physical-intelligence/libero/norm_stats.json`. The tokenizer is stored separately under `openpi-cache` and passed via `tokenizer_cache`, because this version of OpenPI modifies cache directory permissions.

### OpenWAM

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-LIBERO --revision 110b07e4d5581c81520a77419cbb0e9371df231b \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO"
```

### VPP2 and InternW0-Delta

```bash
hf download Haodong082399/VPP2 --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include "checkpoints/libero/*" "checkpoints/Wan2.1-I2V-14B-480P/**" \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download InternRobotics/InternW0-Delta-Libero --revision 00524e29e160b2f092bf6c5a47e325301a31fb90 \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-Libero"
hf download Alibaba-DAMO-Academy/RynnBrain1.1-2B --revision 36069aa841fc58f500d307316cbfdf379777ce8a \
  --local-dir "$WORLDAAKIT_MODELS/Alibaba-DAMO-Academy/RynnBrain1.1-2B"
```

For `vpp2`, `checkpoint` points to `checkpoints/libero` and `wan` points to `checkpoints/Wan2.1-I2V-14B-480P`.
For `internw0-delta`, `checkpoint` points to the directory containing `libero.pt`, `vlm` points to RynnBrain1.1-2B, and `models` is the backbone root directory,
which must contain `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json` as well as `Wan2.2_VAE.safetensors` and `models_t5_umt5-xxl-enc-bf16.safetensors` under `DiffSynth-Studio/Wan-Series-Converted-Safetensors/` (the latter is published only on ModelScope).
InternW0-Δ officially reports numbers on LIBERO-Plus, so results on `libero-unified` are not directly comparable with those numbers.

### Cosmos 3 Edge

All Cosmos 3 Edge LIBERO policies share the model ID `cosmos3-edge-policy`. The `binding` option points to a verified binding file, and `framework_source` points to the cosmos-framework checkout recorded in that binding. The `release` option selects the release variant (such as `cosmos3-edge-libero10-ubr`) and defaults to the release recorded in the binding.

Edge uses dedicated action checkpoints (the base `nvidia/Cosmos3-Edge` checkpoint cannot be substituted):

```bash
hf download ubr-physical-ai/cosmos3-edge-libero10 --revision cf185ad9cb463ee5ba5bfa053e5328e6111d66f8 \
  --local-dir "$WORLDAAKIT_MODELS/ubr-physical-ai/cosmos3-edge-libero10"
```

Following the [Cosmos3 LIBERO preparation instructions](../robotics.md#libero-evaluation-profiles), you also need the VAE, FlashAttention overlay,
cosmos-framework pinned to `0c60e9800886b0e1279b8d1c607d2bdd4639d8c4`, and the verified
`worldaakit_models/ubr-physical-ai/cosmos3-edge-libero10/binding/binding.json` and `framework-manifest.json`.

**The repository's `cosmos3_policy.libero.prepare` CLI handles Nano exports only and is not a one-click preparer for Edge DCP checkpoints.**
Edge requires a binding already verified for that release. Downloading the weights alone is not sufficient to run. Existing bindings can be reused directly as long as their absolute paths and hash mappings remain intact.

### Download Receipts

Episode-level resume (`episode_cache_dir`) and the Qwen feedback controller identify checkpoints via `.massworld-download-complete.json` inside the checkpoint directory,
and refuse to run if any file has been modified. Write the receipt after downloading:

```bash
python -m worldaakit.harness.download_receipt "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO" \
  --repo OpenWAM/OpenWAM-Alpha-Sim-LIBERO --revision 110b07e4d5581c81520a77419cbb0e9371df231b
```

For directories downloaded via `hf download --local-dir`, the tool verifies each file's revision and hash against Hugging Face's download metadata so identical complete downloads yield the same fingerprint.
For other sources (π0.5 GCS checkpoints, ModelScope), pass `--provider gcs` (or the appropriate provider) to record SHA-256 checksums of the local files.

## Minimal Examples

### π0.5 × LIBERO (OSC Route)

```bash
args=(
  --model pi05 --benchmark libero
  --model-option checkpoint="$WORLDAAKIT_MODELS/pi05_libero"
  --model-option environment="$OPENPI_PYTHON"
  --model-option tokenizer_cache="$WORLDAAKIT_MODELS/openpi-cache"
  --benchmark-option 'tasks=["libero_spatial/0"]'
  --benchmark-option episodes=1
  --benchmark-option libero_config="$LIBERO_CONFIG"
  --benchmark-option assets_manifest="$LIBERO_UNIFIED_ASSETS_MANIFEST"
  --benchmark-option runtime_freeze="$LIBERO_UNIFIED_FREEZE"
  --benchmark-option egl_manifest="$LIBERO_EGL_MANIFEST"
  --output-dir outputs/libero-minimal
)
worldaakit setup "${args[@]}"
worldaakit run "${args[@]}" --preflight
```

`pi05` and `libero` share only `robot.libero.osc_pose`, which the framework binds automatically. Default hyperparameters are `seed=0`, `wait_steps=5`, `max_steps=600`, and `replan_steps=5`, all overridable via `--benchmark-option`.

### Qwen3.8-27B / Hosted VLMs × LIBERO (Chat Feedback Route)

Run [qwen3.8-27b_libero_feedback.yaml](../../../examples/libero/qwen3.8-27b_libero_feedback.yaml) for local `hf-chat` (example loading Qwen3.8-27B) or [api_libero_feedback.yaml](../../../examples/libero/api_libero_feedback.yaml) for a hosted `openai-chat` endpoint. The framework binds `chat` automatically and runs the built-in measured-feedback scaffold.

## Configurations

Each preset corresponds to a full-scale configuration under `examples/libero/` (`tasks` is unset so all tasks and episodes run).
Checkpoint paths use `${WORLDAAKIT_MODELS}/...`, data paths use `${WORLDAAKIT_DATA}/...`, and other prepared assets use the environment variables listed below.

```bash
worldaakit suite plan --config examples/libero/pi05_libero_unified.yaml
worldaakit suite setup --config examples/libero/pi05_libero_unified.yaml
worldaakit suite run --config examples/libero/pi05_libero_unified.yaml --preflight
```

### Action Policies (OSC Route)

`libero`, LIBERO `8f1084e` (`${WORLDAAKIT_DATA}/libero-unified`), default `seed=0`, `wait_steps=5`, `max_steps=600`, 50 episodes per task. For the physics stack and asset manifests, see [Unified LIBERO](../robotics.md#unified-libero).

| Score Group | Config | Checkpoint |
|---|---|---|
| `pi05` | [pi05_libero_unified.yaml](../../../examples/libero/pi05_libero_unified.yaml) | OpenPI `pi05_libero`, see [π0.5](#π05) |
| `openwam_alpha` | [openwam_libero_unified.yaml](../../../examples/libero/openwam_libero_unified.yaml) | [OpenWAM-Alpha-Sim-LIBERO](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO) `110b07e` |
| `cosmos3_nano_fwd4xl_liberoall_5k` | [cosmos3_nano_libero_unified.yaml](../../../examples/libero/cosmos3_nano_libero_unified.yaml) | [fwd4xl/cosmos3-nano-policy-liberoall-5k](https://huggingface.co/fwd4xl/cosmos3-nano-policy-liberoall-5k) `6479833` |
| `cosmos3_edge_selftrained_iter5000_ema` | [cosmos3_edge_selftrained_libero_unified.yaml](../../../examples/libero/cosmos3_edge_selftrained_libero_unified.yaml) | Self-trained weights (not yet published; placeholder path) |
| `cosmos3_super_selftrained_iter5000_ema` | [cosmos3_super_selftrained_libero_unified.yaml](../../../examples/libero/cosmos3_super_selftrained_libero_unified.yaml) | Self-trained weights (not yet published; placeholder path) |
| `vpp2` | [vpp2_libero_unified.yaml](../../../examples/libero/vpp2_libero_unified.yaml) | [VPP2](https://huggingface.co/Haodong082399/VPP2) `checkpoints/libero` |
| `internw0_delta` | [internw0_delta_libero_unified.yaml](../../../examples/libero/internw0_delta_libero_unified.yaml) | [InternW0-Delta-Libero](https://huggingface.co/InternRobotics/InternW0-Delta-Libero), see [VPP2 and InternW0-Delta](#vpp2-and-internw0-delta) |

[libero_unified.yaml](../../../examples/libero/libero_unified.yaml) runs all seven groups sequentially in a single suite. The three Cosmos 3 groups execute all 16 actions in each chunk before querying again (`replan_steps: 16`).

### Multimodal Chat Models (Chat Feedback Route)

Any multi-image interleaved `chat` model can run directly on `libero`, driven by the benchmark's built-in measured-feedback scaffold:

| Preset | Config | Model & Settings |
|---|---|---|
| Local Qwen3.8-27B | [qwen3.8-27b_libero_feedback.yaml](../../../examples/libero/qwen3.8-27b_libero_feedback.yaml) | `hf-chat` (local BF16, `display_name: qwen3.8-27b`), `feedback_protocol: A1`, `memory: true`, 50 episodes per task |
| Hosted OpenAI-Compatible API | [api_libero_feedback.yaml](../../../examples/libero/api_libero_feedback.yaml) | `openai-chat` (`request_profile`: `deepseek` / `kimi` / `minimax`), `feedback_protocol: A1` |
| Strict JSON Feedback Protocol A | [api_libero_feedback_protocol_a.yaml](../../../examples/libero/api_libero_feedback_protocol_a.yaml) | `openai-chat` (e.g., `gpt-6-astra`), `feedback_protocol: A`, 10 episodes per task |

The parsing mode is selected via benchmark option `feedback_protocol`: default `A1` accepts a single fenced code block or embedded JSON object when the full reply is not pure JSON, whereas `A` accepts only replies whose entire body is one JSON object.

### Environment Variables

| Variable | Contents |
|---|---|
| `LIBERO_CONFIG` | LIBERO configuration directory containing `config.yaml` |
| `LIBERO_UNIFIED_ASSETS_MANIFEST`, `LIBERO_UNIFIED_FREEZE` | Unified-profile asset manifest and `worldaakit-libero-unified` package freeze, see [Unified LIBERO](../robotics.md#unified-libero) |
| `LIBERO_EGL_MANIFEST` | Isolated EGL runtime manifest |
| `COSMOS3_FRAMEWORK` | Model-side cosmos-framework checkout for Cosmos 3 action policies |
| `QWEN38_27B_CHECKPOINT` | Qwen3.8-27B checkpoint directory |

If the `vpp2` or `internw0-delta` environment lacks base framework dependencies, set the model option `python_extras` (see [Environment Setup](#environment-setup)).
