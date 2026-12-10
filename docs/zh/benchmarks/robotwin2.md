# RoboTwin 2.0

**T4 动作推断、规划与应用效用** · `robotwin2` · 双臂机器人原生封存评测

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。

## 契约

`robotwin2` 是一个 Benchmark ID，接受两份契约，共用任务、封存初态和评分。运行记录标明实际绑定的契约。

| 契约 | 模型收到 | 模型返回 | 实现它的模型 |
|---|---|---|---|
| `robot.robotwin.joint` | 头部与左右腕三路相机、14 维关节状态、双臂末端位姿（xyz 与 xyzw 四元数）和夹爪开度、指令 | 14 维绝对关节位置：每臂 6 个关节加夹爪 | `pi05`、`vpp2`、`internw0-delta`、`cosmos3-edge-policy`、`cosmos3-nano-policy`、`cosmos3-super-policy` |
| `robot.robotwin.eef` | 同上 | 16 维绝对末端位姿：每臂位置、xyzw 四元数、夹爪 | `openwam-alpha-robotwin` |

两份契约的观测相同，区别在环境执行哪种命令，所以分为两份。模型原生输出的换算由模型完成，例如 OpenWAM 原生输出 6D 旋转，在模型 adapter 里换成四元数后实现 `robot.robotwin.eef`。

## 数据获取

```bash
hf download TianxingChen/RoboTwin2.0 background_texture.zip embodiments.zip objects.zip --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/robotwin/assets"
```

解压三个资产包。
```bash
for part in background_texture embodiments objects; do
  unzip "$WORLDAAKIT_DATA/robotwin/assets/$part.zip" -d "$WORLDAAKIT_DATA/robotwin/assets"
done
```

检查 `assets/{background_texture,embodiments,objects}` 存在，固定源码由 `setup` 拉取。

## 环境配置

仿真用 `worldaakit-robotwin2`（[固定 RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4)、SAPIEN、cuRobo）。策略环境按模型准备：

| 模型 | 环境 | 安装 |
|---|---|---|
| `pi05` | `worldaakit-lerobot-pi05` | 固定 [LeRobot](https://github.com/huggingface/lerobot/tree/e0d50211ef236143ae867228662b7dfaba554f02) 的 π0.5 PyTorch 实现 |
| `openwam-alpha-robotwin` | `worldaakit-openwam` | [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/1204dde1b9e9c232131fc99a3f2c6b78330e7f64#installation) |
| `vpp2` | `worldaakit-vpp2` | [VPP2 固定版](https://github.com/roboterax/video-prediction-policy-2/tree/ed398648fac3a0d7fb1e1eb9179db9d71cf326de) |
| `internw0-delta` | `worldaakit-internw0-delta` | [InternW0-Delta 固定版](https://github.com/InternRobotics/InternW0-Delta/tree/90801baa3bdc7829c1e4989edfe3d0fb2410ea6a) |

各环境均用自身 Python 安装 `-e .`。仿真环境与策略环境的固定包清单见 [`environments/robotics`](../../../environments/robotics/README_zh-CN.md)。

## 模型下载

π0.5 使用在 RoboTwin 数据上微调的 LeRobot 权重，通过 `checkpoint` 选项传入。另需 PaliGemma tokenizer 目录（`tokenizer.json`、`tokenizer.model` 等），由 `tokenizer` 选项传入：

```bash
hf download SidneyXie/pi05_robotwin --revision e49e2ab6c11f07511573b67261bd129e88d0a416 \
  --local-dir "$WORLDAAKIT_MODELS/SidneyXie/pi05_robotwin"
```

OpenWAM：

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full --revision 04b96af53eeeb111c64631f822efcbb82f4b186e \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full"
```

InternW0-Δ 使用官方 Clean2Random 权重（在 clean 示范上训练），另需 RynnBrain1.1-2B 和骨干权重根目录，见 [LIBERO 的说明](libero.md#vpp2-与-internw0-delta)：

```bash
hf download InternRobotics/InternW0-Delta-RoboTwin --revision ee034358829ac834a82bf5ef6a61a67d9c2211bc \
  --local-dir "$WORLDAAKIT_MODELS/InternRobotics/InternW0-Delta-RoboTwin"
```

VPP2 官方没有发布 RoboTwin 权重。`vpp2` 的 `checkpoint` 须指向自行训练并导出的 bundle（`action.pt`、`video.pt`、
`dataset_stats.json`、`manifest.json`，格式 `vpp2-robotwin-bundle-v1`），`wan` 指向 VPP2 发布中的 `checkpoints/Wan2.1-I2V-14B-480P`。

## 最小例子

使用 OpenWAM 运行一个任务、一个回合：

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

使用 π0.5 时，先把 `PALIGEMMA_TOKENIZER` 设为 tokenizer 目录：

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

`pi05` 与 `robotwin2` 共同的只有 `robot.robotwin.joint`，框架据此选择 LeRobot 实现和运行环境。首次推理会编译内核，耗时较长。

`task_config` 只能为 `demo_clean` 或 `demo_randomized`。完整评测使用封存的 expert-feasible 初态、原生判定与分母，见[评测口径](../robotics.md#robotwin-与-robodojo)。

## 复现成绩

每组预设对应 `examples/robotwin2/` 下一份完整全量配置：RoboTwin `0aeea2d`、资源 `TianxingChen/RoboTwin2.0` `9dc9299`，50 个任务各 100 个封存的 `demo_randomized` 回合，seed 0，
unseen 指令（不设 `tasks`）。权重路径写成 `${WORLDAAKIT_MODELS}/...`。配置不写 `environment`，
使用默认 conda 环境名（安装见上文[环境配置](#环境配置)）。GPU 布局按本机调整。
按回合续跑（`episode_cache_dir`）要求权重目录有[下载记录](libero.md#下载记录)。

```bash
worldaakit suite plan --config examples/robotwin2/openwam_robotwin2_full.yaml
worldaakit suite setup --config examples/robotwin2/openwam_robotwin2_full.yaml
worldaakit suite run --config examples/robotwin2/openwam_robotwin2_full.yaml --preflight
```

| 成绩组 | 配置 | 权重 |
|---|---|---|
| `openwam_alpha_full` | [openwam_robotwin2_full.yaml](../../../examples/robotwin2/openwam_robotwin2_full.yaml) | [OpenWAM-Alpha-Sim-RoboTwin-Full](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) `04b96af` |
| `openwam_alpha_clean2random` | [openwam_robotwin2_clean2random.yaml](../../../examples/robotwin2/openwam_robotwin2_clean2random.yaml) | [OpenWAM-Alpha-Sim-RoboTwin-Clean2Random](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random) `9bb9668`，`checkpoint_step_10740.safetensors` |
| `internw0_delta` | [internw0_delta_robotwin2.yaml](../../../examples/robotwin2/internw0_delta_robotwin2.yaml) | [InternW0-Delta-RoboTwin](https://huggingface.co/InternRobotics/InternW0-Delta-RoboTwin) `ee03435` |
| `vpp2` | [vpp2_robotwin2.yaml](../../../examples/robotwin2/vpp2_robotwin2.yaml) | 自训练权重（暂未公开发布，当前为占位路径；另需 VPP2 发布中的 `checkpoints/Wan2.1-I2V-14B-480P`） |
| `pi05` | [pi05_robotwin2.yaml](../../../examples/robotwin2/pi05_robotwin2.yaml) | 自训练权重（暂未公开发布，当前为占位路径；另需 PaliGemma tokenizer，`PALIGEMMA_TOKENIZER`） |
| `cosmos3_edge_selftrained_step9159` | [cosmos3_edge_robotwin2.yaml](../../../examples/robotwin2/cosmos3_edge_robotwin2.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `cosmos3_super_selftrained_step9159` | [cosmos3_super_robotwin2.yaml](../../../examples/robotwin2/cosmos3_super_robotwin2.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |
| `cosmos3_nano_selftrained_step9159` | [cosmos3_nano_robotwin2.yaml](../../../examples/robotwin2/cosmos3_nano_robotwin2.yaml) | 自训练权重（暂未公开发布，当前为占位路径） |

自训练模型都在官方 RoboTwin 2.0 clean 示范（50 个任务 × 50 条，共 2,500 条，LeRobot 格式，绝对 14 维关节动作）上训练，global batch 256：

| 模型 | 训练设置 |
|---|---|
| π0.5 | LeRobot `pi05`，从 `pi05_base` 初始化，10,000 次更新，余弦衰减到峰值学习率的 1% |
| VPP2 | 从 VPP2 RoboDojo 视频权重初始化，10,000 次更新，500 次 warm-up 后余弦衰减到 1% |
| Cosmos 3 Edge / Super | cosmos-framework `f44bc47` 直接微调生成通路与动作模块，500 次 warm-up 的线性调度（周期 10,000），评测第 9,159 次更新的非 EMA 权重 |
| Cosmos 3 Nano | FluxVLA 训练，500 次 warm-up 后线性衰减（周期 10,000），评测第 9,159 次更新 |

配置中的 `${WORLDAAKIT_MODELS}/selftrained/<名称>/` 是占位目录，权重发布时补充下载链接。各 `binding` 目录须包含的文件见[Cosmos 3 动作策略](../robotics.md#cosmos-3-动作策略)。Cosmos 3 Edge 与 Super 另需
cosmos-framework `f44bc47` 源码，Nano 需 FluxVLA `cd9206a` 源码（附带延迟导入可选依赖的补丁），均由 `setup` 获取，
`framework_source`、`flux_source` 可改用本地源码树。Super 用两张卡运行模型。

### 运行选项

- `curobo_overlay`：固定版 cuRobo 没有本机 GPU 架构的编译内核时，指向一份为该架构编译的 cuRobo（含 `build-manifest.json`）。它排在仿真进程的 `PYTHONPATH` 最前，构建清单的哈希写入结果，不改任务与判定。
- `rollout_chunk_size: 1`：每个仿真进程运行一个回合，配合 `episode_cache_dir` 按回合续跑。
- `lanes`：每个 lane 一个仿真槽位，`gpu` 是仿真 GPU，`model.gpus` 是模型 GPU，两卡模型写 `"0,1"`。增加 lane 可并行多个任务。
