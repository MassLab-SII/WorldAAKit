# LIBERO

**T4 动作推断、规划与应用效用** · 机器人操作成功率评测。LIBERO 统一为一个 Benchmark ID `libero`（保留过渡别名 `libero-unified`），支持 OSC 动作策略与多图 `chat` 模型两种路线，共用统一物理栈与评分。

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。

## 契约

LIBERO 环境每步执行 robosuite `OSC_POSE` 控制器的 7 维末端增量。按模型能力分为三份契约：

| 契约 | 模型收到 | 模型返回 |
|---|---|---|
| `robot.libero.osc_pose` | 正立的主视角与腕部相机（256 像素）、世界系末端位置与 xyzw 四元数、两指位置、指令 | 一段 7 维动作：位置、轴角旋转、夹爪（−1 开，+1 合） |
| `robot.libero.osc_pose_joints` | 同 `robot.libero.osc_pose`，另加 7 个手臂关节角（rad） | 同 `robot.libero.osc_pose` |
| `chat`（`image`、`multi_image`、`interleaved`） | 由 Benchmark 测量反馈脚手架组装的双相机图像、实测状态、上一条命令反馈与预算 | JSON 决策 `{program, memory}`，由 Benchmark 编译并经非学习 OSC 伺服执行 |

图像缩放、旋转表示换算、夹爪编码和一次返回几步都由动作模型自身完成（例如 OpenWAM 和 Cosmos 3 在模型 adapter 内把 rot6d 转成轴角后实现 `robot.libero.osc_pose`）。通用多图 VLM（如 `hf-chat`、`openai-chat`）无需专用模型入口，直接走 `chat` 路线即可参加同一套 LIBERO 评测。

实现各契约的模型：

| 契约 | 模型 ID |
|---|---|
| `robot.libero.osc_pose` | `pi05`、`openwam-alpha-libero`、`vpp2`、`cosmos3-edge-policy`、`cosmos3-nano-policy`、`cosmos3-super-policy` |
| `robot.libero.osc_pose_joints` | `internw0-delta` |
| `chat` | `hf-chat`、`openai-chat`、`cosmos3-edge`、`cosmos3-nano`、`cosmos3-super`、`hy-embodied-vlm-1.0-a3b` |

以 `worldaakit catalog matrix` 的输出为准。

## 入口与参数

| Benchmark ID | 接受的契约 | 默认评测口径 |
|---|---|---|
| `libero`（别名 `libero-unified`） | `robot.libero.osc_pose`、`robot.libero.osc_pose_joints`、`chat` | 统一物理栈（LIBERO `8f1084e`），默认 `seed=0`、`wait_steps=5`、`max_steps=600`、OSC 路线 `replan_steps=5` |

- **超参数均可配置**：可通过 benchmark 选项设置 `seed`、`wait_steps`、`max_steps`、`replan_steps`（仅 OSC 路线）、`episodes`（1..50）与 `tasks`（例如 LIBERO-10 子集填 `libero_10/0`..`libero_10/9`）。完整跑完默认口径记 `protocol_complete: true`，自定义超参数完整跑完记 `configured_complete: true`、`protocol_complete: false`。
- `vpp2` 和 `internw0-delta` 每次只返回 1 步，按各自设置在模型内部每 10 步重规划。
- `libero-unified-rot6d` 和 `libero-unified-rot6d-step` 作为过渡别名，分别注入 `replan_steps=16` 和 `1`。

完整参数、成功率聚合方式和实现要点见[评测口径](../robotics.md#libero-评测口径)。

## 数据获取

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$WORLDAAKIT_DATA/libero-unified"
git -C "$WORLDAAKIT_DATA/libero-unified" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
```

`libero_root` 默认指向 `$WORLDAAKIT_DATA/libero-unified`，须含 `libero/libero/{assets,bddl_files,init_files}`，无需训练演示。

## 环境配置

仿真和模型各用自己的环境。仿真环境统一使用 `worldaakit-libero-unified`（固定物理栈、`assets_manifest`、`runtime_freeze`、`egl_manifest`、`libero_config`，生成方式见[统一 LIBERO](../robotics.md#统一-libero)）。

模型环境由模型决定：`pi05` 用 `worldaakit-openpi`，OpenWAM 用 `worldaakit-openwam`，Cosmos 3 动作策略用 `worldaakit-cosmos3-libero`。
`vpp2` 用 `worldaakit-vpp2`，按 [VPP2 固定版](https://github.com/roboterax/video-prediction-policy-2/tree/ed398648fac3a0d7fb1e1eb9179db9d71cf326de) 安装。
`internw0-delta` 用 `worldaakit-internw0-delta`，按 [InternW0-Delta 固定版](https://github.com/InternRobotics/InternW0-Delta/tree/90801baa3bdc7829c1e4989edfe3d0fb2410ea6a) 安装。
这两个环境缺框架基础依赖时，可用 `python_extras` 选项指向一个只装这些包的目录，不改动原环境。
仿真环境与策略环境的固定包清单见 [`environments/robotics`](../../../environments/robotics/README_zh-CN.md)。
完整依赖与清单格式见[机器人最小样例](../robotics.md#最小运行样例)及[统一 LIBERO](../robotics.md#统一-libero)。

### π0.5 的模型环境

`pi05` 绑定 `robot.libero.osc_pose` 时用 OpenPI 的 JAX 实现。模型侧使用 Python 3.11 和上游锁定的 JAX CUDA 12 依赖。以下命令需要 Git、uv 及可访问上游仓库的网络：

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

## 模型下载

同一架构的不同权重共用一个模型 ID，权重由选项传入。

### π0.5

`pi05` 使用 [OpenPI 官方权重](https://github.com/Physical-Intelligence/openpi#pre-trained-models) `pi05_libero`，通过 `checkpoint` 选项传入。在已配置的模型环境中执行：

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

权重目录应包含 `params/manifest.ocdbt` 和 `assets/physical-intelligence/libero/norm_stats.json`。tokenizer 单独放在 `openpi-cache`，由 `tokenizer_cache` 选项传入，因为该版本的 OpenPI 会调整缓存目录的权限。

### OpenWAM

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-LIBERO --revision 110b07e4d5581c81520a77419cbb0e9371df231b \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO"
```

### VPP2 与 InternW0-Delta

```bash
hf download Haodong082399/VPP2 --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include "checkpoints/libero/*" "checkpoints/Wan2.1-I2V-14B-480P/**" \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download InternRobotics/InternW0-Delta-Libero --revision 00524e29e160b2f092bf6c5a47e325301a31fb90 \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-Libero"
hf download Alibaba-DAMO-Academy/RynnBrain1.1-2B --revision 36069aa841fc58f500d307316cbfdf379777ce8a \
  --local-dir "$WORLDAAKIT_MODELS/Alibaba-DAMO-Academy/RynnBrain1.1-2B"
```

`vpp2` 的 `checkpoint` 指向 `checkpoints/libero`，`wan` 指向 `checkpoints/Wan2.1-I2V-14B-480P`。
`internw0-delta` 的 `checkpoint` 指向含 `libero.pt` 的目录，`vlm` 指向 RynnBrain1.1-2B。`models` 是骨干权重根目录，
须含 `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json` 和 `DiffSynth-Studio/Wan-Series-Converted-Safetensors/` 下的
`Wan2.2_VAE.safetensors`、`models_t5_umt5-xxl-enc-bf16.safetensors`（后者只在 ModelScope 发布）。
InternW0-Δ 官方报告的是 LIBERO-Plus，在 `libero-unified` 上的结果不能与之直接比较。

### Cosmos 3 Edge

Cosmos 3 Edge 的 LIBERO 策略都使用模型 ID `cosmos3-edge-policy`。`binding` 选项指向已核验的 binding 文件，`framework_source` 指向它记录的 cosmos-framework 源码。`release` 选项选择发布版本（如 `cosmos3-edge-libero10-ubr`），默认取 binding 中记录的版本。

Edge 使用专用动作权重，基础 `nvidia/Cosmos3-Edge` 不能替代：

```bash
hf download ubr-physical-ai/cosmos3-edge-libero10 --revision cf185ad9cb463ee5ba5bfa053e5328e6111d66f8 \
  --local-dir "$WORLDAAKIT_MODELS/ubr-physical-ai/cosmos3-edge-libero10"
```

还需按 [Cosmos3 LIBERO 准备说明](../robotics.md#libero-评测口径)提供 VAE、FlashAttention overlay、
固定 `0c60e9800886b0e1279b8d1c607d2bdd4639d8c4` 的 cosmos-framework，以及核验后的
`worldaakit_models/ubr-physical-ai/cosmos3-edge-libero10/binding/binding.json` 与 `framework-manifest.json`。

**当前仓库的 `cosmos3_policy.libero.prepare` CLI 只负责 Nano 导出，不是 Edge DCP 的一键准备器。**
Edge 需要已按该 release 核验的 binding，下载权重本身不足以运行。已有 binding 可直接复用，保留其绝对路径与哈希对应。

### 下载记录

续跑（`episode_cache_dir`）与 Qwen 反馈控制器按权重目录中的 `.massworld-download-complete.json` 识别权重，
其中文件改动后拒绝运行。下载完成后写入：

```bash
python -m worldaakit.harness.download_receipt "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO" \
  --repo OpenWAM/OpenWAM-Alpha-Sim-LIBERO --revision 110b07e4d5581c81520a77419cbb0e9371df231b
```

`hf download --local-dir` 下载的目录按 Hugging Face 留下的下载记录逐个核对文件的版本与哈希，同一版本的完整下载得到相同指纹。
其他来源（π0.5 的 GCS 权重、ModelScope）加 `--provider gcs` 等，按现有文件记录 SHA-256。

## 最小例子

### π0.5 × LIBERO（OSC 路线）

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

`pi05` 与 `libero` 之间只有 `robot.libero.osc_pose` 一份共同契约，框架自动绑定。要求重新加载权重并逐步推理时，在最后的 `run` 命令加 `--no-cache`。默认使用 `seed=0`、`wait_steps=5`、`max_steps=600`、`replan_steps=5`，也可通过 `--benchmark-option` 覆盖。

### Qwen3.8-27B / 托管 VLM × LIBERO（Chat 反馈路线）

直接运行 [qwen3.8-27b_libero_feedback.yaml](../../../examples/libero/qwen3.8-27b_libero_feedback.yaml)（本地 `hf-chat`，示例加载 Qwen3.8-27B）或 [api_libero_feedback.yaml](../../../examples/libero/api_libero_feedback.yaml)（托管 `openai-chat`），框架自动绑定 `chat` 契约并启用内置测量反馈脚手架。

## 配置清单

每组预设对应 `examples/libero/` 下一份完整全量配置（不设 `tasks`，跑满全部任务与回合）。
权重路径写成 `${WORLDAAKIT_MODELS}/...`，数据写成 `${WORLDAAKIT_DATA}/...`，其他准备好的资产用下表的环境变量。
配置不写 `environment`，使用默认 conda 环境名（安装见上文[环境配置](#环境配置)）。GPU 布局按本机调整。

```bash
worldaakit suite plan --config examples/libero/pi05_libero_unified.yaml
worldaakit suite setup --config examples/libero/pi05_libero_unified.yaml
worldaakit suite run --config examples/libero/pi05_libero_unified.yaml --preflight
```

### 动作策略（OSC 路线）

`libero`，LIBERO `8f1084e`（`${WORLDAAKIT_DATA}/libero-unified`），默认 `seed=0`、`wait_steps=5`、`max_steps=600`，每任务 50 回合。物理栈与资产清单见[统一 LIBERO](../robotics.md#统一-libero)。

| 成绩组 | 配置 | 权重 |
|---|---|---|
| `pi05` | [pi05_libero_unified.yaml](../../../examples/libero/pi05_libero_unified.yaml) | OpenPI `pi05_libero`，见[π0.5](#π05) |
| `openwam_alpha` | [openwam_libero_unified.yaml](../../../examples/libero/openwam_libero_unified.yaml) | [OpenWAM-Alpha-Sim-LIBERO](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-LIBERO) `110b07e` |
| `cosmos3_nano_fwd4xl_liberoall_5k` | [cosmos3_nano_libero_unified.yaml](../../../examples/libero/cosmos3_nano_libero_unified.yaml) | [fwd4xl/cosmos3-nano-policy-liberoall-5k](https://huggingface.co/fwd4xl/cosmos3-nano-policy-liberoall-5k) `6479833` |
| `cosmos3_edge_selftrained_iter5000_ema` | [cosmos3_edge_selftrained_libero_unified.yaml](../../../examples/libero/cosmos3_edge_selftrained_libero_unified.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `cosmos3_super_selftrained_iter5000_ema` | [cosmos3_super_selftrained_libero_unified.yaml](../../../examples/libero/cosmos3_super_selftrained_libero_unified.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `vpp2` | [vpp2_libero_unified.yaml](../../../examples/libero/vpp2_libero_unified.yaml) | [VPP2](https://huggingface.co/Haodong082399/VPP2) `checkpoints/libero` |
| `internw0_delta` | [internw0_delta_libero_unified.yaml](../../../examples/libero/internw0_delta_libero_unified.yaml) | [InternW0-Delta-Libero](https://huggingface.co/InternRobotics/InternW0-Delta-Libero)，见 [VPP2 与 InternW0-Delta](#vpp2-与-internw0-delta) |

[libero_unified.yaml](../../../examples/libero/libero_unified.yaml) 在一个 suite 中依次运行这七组。Cosmos 3 的三组每段 16 步动作全部执行后再查询（`replan_steps: 16`）。

### 多模态对话模型（Chat 反馈路线）

任意支持多图交错的 `chat` 模型都可直接评测 `libero`，由 Benchmark 内置的测量反馈脚手架负责提示词、`{program, memory}` 解析、记忆、调用预算与非学习 OSC 伺服：

| 预设 | 配置 | 模型与设置 |
|---|---|---|
| 本地 Qwen3.8-27B | [qwen3.8-27b_libero_feedback.yaml](../../../examples/libero/qwen3.8-27b_libero_feedback.yaml) | `hf-chat`（本地 BF16，`display_name: qwen3.8-27b`），`feedback_protocol: A1`，`memory: true`，每任务 50 回合 |
| 托管 OpenAI 兼容 API | [api_libero_feedback.yaml](../../../examples/libero/api_libero_feedback.yaml) | `openai-chat`（支持 `request_profile`: `deepseek` / `kimi` / `minimax`），`feedback_protocol: A1` |
| 严格 JSON 反馈协议 A | [api_libero_feedback_protocol_a.yaml](../../../examples/libero/api_libero_feedback_protocol_a.yaml) | `openai-chat`（如 `gpt-6-astra`），`feedback_protocol: A`，每任务 10 回合 |

反馈解析模式由 benchmark 选项 `feedback_protocol` 选择：默认 `A1` 在整段回复不是纯 JSON 时接受唯一代码块或内嵌 JSON 对象，`A` 仅接受整段为一个 JSON 对象的回复。

### 环境变量

| 变量 | 内容 |
|---|---|
| `LIBERO_CONFIG` | 含 `config.yaml` 的 LIBERO 配置目录 |
| `LIBERO_UNIFIED_ASSETS_MANIFEST`、`LIBERO_UNIFIED_FREEZE` | 统一物理栈的资产清单与 `worldaakit-libero-unified` 包清单，见[统一 LIBERO](../robotics.md#统一-libero) |
| `LIBERO_EGL_MANIFEST` | 隔离 EGL 运行时清单 |
| `COSMOS3_FRAMEWORK` | Cosmos 3 动作策略模型侧的 cosmos-framework 源码目录 |
| `QWEN38_27B_CHECKPOINT` | Qwen3.8-27B 权重目录 |

`vpp2` 和 `internw0-delta` 的环境缺框架基础依赖时，可设模型选项 `python_extras`（见[环境配置](#环境配置)）。
