# RoboDojo

**T4 动作推断、规划与应用效用** · `robodojo` · 机器人策略或带工具的多模态 Agent 在 Isaac Sim 中闭环执行任务。

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。

## 契约

`robodojo` 是一个 Benchmark ID，接受三份契约。三条路线使用同一套任务和成功率指标，运行记录标明实际绑定的契约。

| 契约 | 模型收到 | 模型返回 | 实现它的模型 |
|---|---|---|---|
| `robot.robodojo.joint` | 每个环境槽位的三路相机（头部、左右腕）、双臂状态、指令 | 每个槽位一段双臂关节动作：每臂 6 个关节加夹爪 | `pi05`、`internw0-delta`、`cosmos3-edge-policy`、`cosmos3-nano-policy`、`cosmos3-super-policy` |
| `robot.robodojo.eef` | 同上 | 每个槽位一段双臂末端动作：每臂位置与 wxyz 四元数加夹爪 | `openwam-alpha-robodojo`、`vpp2` |
| `chat[image, multi_image, interleaved, multi_turn, tools, usage]` | 固定 RoboProbe 脚手架发出的多轮对话与工具定义 | 下一条 assistant 消息，可含工具调用 | `openai-chat` |

- **控制轨道由绑定的契约决定。** 绑定 `robot.robodojo.joint` 或 `chat` 时走关节轨道，绑定 `robot.robodojo.eef` 时走末端轨道，不需要再设 `action_type`。
- **`chat` 路线的脚手架属于赛制。** RoboProbe 的智能体、工具与规划器是 Benchmark 的一部分，按提供的 SHA-256 清单校验，所有对话模型共用。
- 对话模型需要支持上表全部六个标志才能匹配。本地的 `cosmos3-edge`、`hf-chat` 等没有声明 `multi_turn`、`tools`、`usage`，需要通过 `openai-chat` 连接支持工具调用的服务。
- `robodojo-roboprobe` 是旧名，等同于绑定 `chat` 的 `robodojo`。
- **逐步观测。** 默认每次请求动作时只发送各环境最新的一帧。端点约束 `observations: every_step` 的模型（`vpp2`、`internw0-delta`）
  要用每个已执行动作之后的观测更新历史或记忆，这时一次调用带上各环境自上次请求以来的全部观测，`steps` 给出每个环境的帧数。

成绩为 42 个逻辑任务、2,100 回合上的五维聚合分数，见[评测口径](../robotics.md#robotwin-与-robodojo)。

## 数据获取

```bash
hf download RoboDojo-Benchmark/RoboDojo --include "Assets/**" --repo-type dataset \
  --revision 1127bda94f172d757386945af3eb3a6754d1a4e6 --local-dir "$WORLDAAKIT_DATA/robodojo"
```

保留 `worldaakit_data/robodojo/Assets/`，固定任务与源码由 `setup` 准备。资源固定在版本 `1127bda`，与固定版 RoboDojo 配套。换资源版本即构成新的评测口径。官方评测使用 seed-1 布局，比较官方成绩时设 `seed=1`。

## 环境配置

仿真用 `worldaakit-robodojo`，按
[固定版 RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921)
安装 Isaac Sim 5.1、固定 IsaacLab/cuRobo 子模块与本项目。需要支持 RTX 渲染的 GPU。
仿真环境与策略环境的固定包清单见 [`environments/robotics`](../../../environments/robotics/README_zh-CN.md)。
接受 Isaac Sim EULA 后才设置 `accept_isaac_eula=true`，示例中的开关表示由运行者确认已接受。

仿真端使用 RoboDojo 配套的 [XPolicyLab `5d0be14`](https://github.com/XPolicyLab/XPolicyLab/tree/5d0be1499634d3176258c8f2e31f5fe816497b0a)。
策略环境按模型准备，策略包来自 [XPolicyLab 固定版 `4a9e3af`](https://github.com/XPolicyLab/XPolicyLab/tree/4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e)：

| 模型 | 环境 | 安装 |
|---|---|---|
| `pi05` | `worldaakit-pi05-robodojo` | `policy/Pi_05`（OpenPI，JAX） |
| `openwam-alpha-robodojo` | `worldaakit-openwam-robodojo` | `policy/OpenWAM` |
| `vpp2` | `worldaakit-vpp2` | `policy/VPP2` |
| `internw0-delta` | `worldaakit-internw0-delta-robodojo` | `policy/InternW0_delta` |

RoboProbe 另需固定脚手架源码与清单，见[Agent 接入](../robotics.md#robotwin-与-robodojo)。

## 模型下载

π0.5 使用社区发布的 RoboDojo 10 任务权重（step 15000），通过 `checkpoint` 选项传入：

```bash
hf download cjgogo/RoboDojo-pi05-checkpoints --revision c9d496dd7901f4d7bf9055fb88b41cb66aea3e36 \
  --include "checkpoints/sim-10task/15000/**" \
  --local-dir "$WORLDAAKIT_MODELS/cjgogo/RoboDojo-pi05-checkpoints"
```

权重目录须含 `params/` 和 `assets/arx_x5_sim/norm_stats.json`。PaliGemma tokenizer 放在 `tokenizer_cache` 选项指向的目录下（`big_vision/paligemma_tokenizer.model`），获取方式见 [LIBERO 的模型下载](libero.md#模型下载)。

OpenWAM：

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboDojo --revision 2c1302294e3ba8319bbdb2c803b7a27de9292d03 \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
```

VPP2 与 InternW0-Δ 的官方 RoboDojo 权重：

```bash
hf download Haodong082399/VPP2 --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include "checkpoints/joint2b_s100000/*" "checkpoints/Wan2.1-I2V-14B-480P/**" \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download InternRobotics/InternW0-Delta-RoboDojo --revision 4e705865a063ecc47a614c8810a3b2c65f16accb \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-RoboDojo"
```

`vpp2` 的 `checkpoint` 指向发布根目录。`internw0-delta` 的 `checkpoint` 指向含 `robodojo.pt` 的目录，`wan` 指向 Wan2.2-TI2V-5B，
`vlm` 指向 RynnBrain1.1-2B（下载见 [LIBERO 的说明](libero.md#vpp2-与-internw0-delta)）。
VPP2 的包每次调用只处理一个环境，按官方发布的运行方式设 `num_envs=1`。InternW0-Δ 一次调用处理全部运行中的环境。

## 最小例子

### OpenWAM，末端轨道

一个任务、一个回合：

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

模型 GPU 0、仿真 GPU 1，按实际机器调整。该单任务结果不等同于全任务五维聚合分数。

### π0.5，关节轨道

把上例的模型换成 `pi05` 并传入权重：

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

`pi05` 实现三个环境的契约，与 `robodojo` 共同的只有 `robot.robodojo.joint`，框架据此选择 XPolicyLab 的推理实现和运行环境。全量配置见[复现成绩](#复现成绩)。

### 对话模型，RoboProbe 脚手架

基础权重见[公共下载](README.md#edge-基础权重)。在 [Edge 服务环境](README.md#edge-chat-服务环境)按 [NVIDIA 模型卡](https://huggingface.co/nvidia/Cosmos3-Edge#vllm)启动：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge" \
  --served-model-name cosmos3-edge --host 127.0.0.1 --port 8000 --max-model-len 131072 \
  --limit-mm-per-prompt '{"image":128,"video":0}'
```

服务需支持图像输入和结构化工具调用。上述命令仅启动基础服务，接入自定义 VLM 时请按模型与 vLLM 版本配置对应的 tool parser，并确认服务端支持 `tools`、`tool_choice=auto` 及结构化 `tool_calls`。不需要动作 SFT 权重或额外裁判。

先设置 `ROBOPROBE_SOURCE` 与 `ROBOPROBE_MANIFEST`（指向另行提供的 RoboProbe 源码检出目录及其文件 SHA-256 清单）：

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

`openai-chat` 同时实现 `chat` 和 `service.openai_chat_completions`，与 `robodojo` 共同的只有 `chat`。这条路线固定一个环境、关节轨道。结果同时记录对话模型与脚手架身份。工具调用能否正常完成仍需目标服务实测。

## 复现成绩

每组预设对应 `examples/robodojo/` 下一份完整全量配置：RoboDojo `c3af1ac`、Hugging Face 资源 `1127bda`、官方 seed-1 布局、`arx_x5`，
42 个逻辑任务共 2,100 回合（不设 `tasks`）。权重路径写成 `${WORLDAAKIT_MODELS}/...`。
配置不写 `environment`，使用默认 conda 环境名（安装见上文[环境配置](#环境配置)）。GPU 布局按本机调整。
接受 Isaac Sim EULA 后把 `accept_isaac_eula` 改为 `true`。按回合续跑要求权重目录有[下载记录](libero.md#下载记录)。

```bash
worldaakit suite plan --config examples/robodojo/openwam_robodojo.yaml
worldaakit suite setup --config examples/robodojo/openwam_robodojo.yaml
worldaakit suite run --config examples/robodojo/openwam_robodojo.yaml --preflight
```

| 成绩组 | 配置 | 权重 |
|---|---|---|
| `pi05` | [pi05_robodojo.yaml](../../../examples/robodojo/pi05_robodojo.yaml) | [cjgogo/RoboDojo-pi05-checkpoints](https://huggingface.co/cjgogo/RoboDojo-pi05-checkpoints) `c9d496d` 的 `sim-10task/15000` |
| `openwam_alpha` | [openwam_robodojo.yaml](../../../examples/robodojo/openwam_robodojo.yaml) | [OpenWAM-Alpha-Sim-RoboDojo](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo) `2c13022` |
| `vpp2` | [vpp2_robodojo.yaml](../../../examples/robodojo/vpp2_robodojo.yaml) | [VPP2](https://huggingface.co/Haodong082399/VPP2) `04824dd` |
| `internw0_delta` | [internw0_delta_robodojo.yaml](../../../examples/robodojo/internw0_delta_robodojo.yaml) | [InternW0-Delta-RoboDojo](https://huggingface.co/InternRobotics/InternW0-Delta-RoboDojo) `4e70586`、Wan2.2-TI2V-5B、RynnBrain1.1-2B |
| `cosmos3_edge_robodojo_ft10000` | [cosmos3_edge_robodojo.yaml](../../../examples/robodojo/cosmos3_edge_robodojo.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `cosmos3_super_robodojo_ft10000` | [cosmos3_super_robodojo.yaml](../../../examples/robodojo/cosmos3_super_robodojo.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `cosmos3_nano_fluxvla_step10000` | [cosmos3_nano_robodojo_fluxvla.yaml](../../../examples/robodojo/cosmos3_nano_robodojo_fluxvla.yaml) | [limxdynamics/FluxVLAEngine](https://huggingface.co/limxdynamics/FluxVLAEngine) `1b24eb9` 的 `cosmos3_nano_robodojo_full_finetune_bs2048`，step 10000 |
| `cosmos3_nano_selftrained_10000` | [cosmos3_nano_robodojo_selftrained.yaml](../../../examples/robodojo/cosmos3_nano_robodojo_selftrained.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |

自训练的三组都在 RoboDojo 官方训练集（Hugging Face `RoboDojo-Benchmark/RoboDojo` `63fcc04`，35 个任务 3,500 条，25 Hz，绝对 14 维关节动作）上训练：

| 模型 | 训练设置 |
|---|---|
| Cosmos 3 Edge | FluxVLA 微调，评测第 10,000 次更新 |
| Cosmos 3 Super | 基础权重 `nvidia/Cosmos3-Super` `f543c56`，直接微调生成通路与动作模块，global batch 256，10,000 次更新，AdamW 学习率 5e-5（动作模块 ×5），500 次 warm-up 后线性衰减到 0，评测 BF16 非 EMA 权重 |
| Cosmos 3 Nano | FluxVLA 训练，global batch 256，10,000 次更新，500 次 warm-up 后线性衰减 |

配置中的 `${WORLDAAKIT_MODELS}/selftrained/<名称>/` 是占位目录，权重发布时补充下载链接。各 `binding` 目录须包含的文件见[Cosmos 3 动作策略](../robotics.md#cosmos-3-动作策略)。`setup` 获取模型源码：FluxVLA 的三组用
FluxVLA `cd9206a`（附带的补丁让未安装依赖的可选策略延迟导入），Super 用 cosmos-framework `f44bc47`。设 `flux_source`、
`framework_source` 可改用本地源码树。Super 用两张卡运行模型。

对话模型用 RoboProbe 脚手架（另行提供的 `5230075` 源码检出，通过 `ROBOPROBE_SOURCE` 与 `ROBOPROBE_MANIFEST` 配置），见[对话模型，RoboProbe 脚手架](#对话模型roboprobe-脚手架)：

| 成绩组 | 配置 | 模型与设置 |
|---|---|---|
| `qwen38_27b_roboprobe_scored` | [openai_chat_robodojo.yaml](../../../examples/robodojo/openai_chat_robodojo.yaml) | Qwen3.8-27B，思考开启、reasoning effort medium（配置中的 `extra_body`），`execution_profile: bounded_joint_path_v1`，2,100 回合 |
| `deepseek_v4_1_flash`、`kimi`、`minimax_m3_1_flash` | 同上 | 托管 API，reasoning effort high，模型选项 `request_profile` 依次为 `deepseek`、`kimi`、`minimax`（改写见 [LIBERO 多模态对话模型](libero.md#多模态对话模型chat-反馈路线)），每个任务第一轮 10 个布局（`start_episode: 0`、`episodes: 10`，共 420 回合） |

### 运行选项

- `accept_isaac_eula`：仓库中的配置都为 `false`，`plan` 因此报 `blocked`。运行者接受 NVIDIA Isaac Sim EULA 后改为 `true`。
- `python_extras`（模型选项）：策略环境缺少框架基础依赖（如 `msgpack_numpy`、`jsonschema`）时，指向用 `pip install --target <目录>` 装好这些包的目录。它排在模型 `PYTHONPATH` 最前，不改动策略环境。
- `vulkan_compat`：NVIDIA R595 驱动上 Isaac Sim 5.1 的 RTX 渲染所需的进程内 Khronos Profiles 层，用 `scripts/isaac51-rtx-compat/` 的 `build.sh` 与 `prepare.py` 生成，只作用于仿真进程，不安装驱动或系统层。
- `policy_gpu`、`simulator_gpu`：策略与仿真各用一张卡。Cosmos 3 的配置改用 `lanes`：`model.gpus` 是策略 GPU（两卡写 `"0,1"`），仿真在 lane 的 `gpu` 之后第 `simulator_gpu_offset` 张卡。
- `simulator_gpu_pool`：仿真进程丢失 GPU 时可换用的卡，只改放置，不改任务、回合、种子与计分。
- `num_envs`：每个仿真进程并行的环境数，按配置保留（VPP2 为 1，其余为 10）。`attempts` 是原生任务异常退出后的整任务尝试次数。
