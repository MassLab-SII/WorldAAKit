# 示例配置

| WorldAA 任务 | 从这些示例开始 |
|---|---|
| T1 世界基础理解 | [CV-Bench](cv-bench/cosmos3-edge.yaml) · [其他 T1 配置](#t1-世界基础理解) |
| T2 世界生成与未来预测 | [WorldModelBench](worldmodelbench/) · [PhyGround](phyground/) · [VBench 2.0](vbench2/) · [Physics-IQ](physics-iq-verified/) |
| T3 交互式世界响应 | [StEvo 生成并评分](stevo/stevo-wan2.2-qwen.yaml) · [WBench](wbench/) · [EWMBench](ewmbench/) · [DreamGen Bench](dreamgenbench/) · [WorldOlympiad 模板](worldolympiad/template.yaml) · [RBench 生成与评分](rbench/README.md) · [World-in-World](world-in-world/README.md) |
| T4 动作推断、规划与应用效用 | [VidMan (CALVIN)](vidman-calvin/) · [LIBERO](libero/) · [RoboTwin 2.0](robotwin2/) · [RoboDojo](robodojo/) |

如需一次运行多个视频生成基准，请参考[生成套件](suites/generation-benchmarks.yaml)。首次安装可用 [Mock](mock/suite.yaml) 自检。

已有生成视频时，StEvo 可使用[单独评分配置](stevo/stevo-recorded-qwen.yaml)和[启动脚本](stevo/run.sh)。RBench 提供[单独评分](rbench/rbench-scoring.yaml)及[生成与评分的组合配置](rbench/rbench-combined.yaml)。机器人策略的环境准备和启动命令见[最小运行样例](../docs/zh/robotics.md#最小运行样例)。

所有 suite 示例统一使用 `id` 展开写法：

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

`model.id` 选择模型适配器，`model.endpoint` 选择其能力；省略 endpoint 时由框架匹配。
模型选项和生成参数分别放在 `model.options` 与 `model.parameters`，评测选项放在
`benchmark.options`。矩阵配置中的 `models` / `benchmarks` 列表项也使用 `id` 对象。
裁判在 `benchmark.options.judge` 中配置；API 模型的 `model.options.model` 指定服务端模型名。

## T2 世界生成与未来预测

T2 的视频生成配置按 Benchmark 分目录存放：[WorldModelBench](worldmodelbench/)、
[PhyGround](phyground/)、[VBench2](vbench2/)和 [Physics-IQ Verified](physics-iq-verified/)。
YAML 中的相对路径相对于配置文件所在目录。

### Physics-IQ Verified 结果与提示词

各模型配置使用下表的默认提示词。冻结扩写 BPP 使用固定的 NVIDIA 公开文本；
基础 BPP 使用 benchmark 自带文本。运行时不额外扩写。

| 模型 | 报告分数（%，单次） | 默认提示词 | 配置 |
|---|---:|---|---|
| Cosmos3 Super Image2Video | 44.63 | 冻结扩写 BPP | [Super](physics-iq-verified/physics-iq-cosmos3-verified.yaml) |
| Cosmos3 Edge | 32.30 | 冻结扩写 BPP | [Edge](physics-iq-verified/physics-iq-cosmos3-edge-verified.yaml) |
| Cosmos3 Nano | 35.00 | 基础 BPP | [Nano](physics-iq-verified/physics-iq-cosmos3-nano-verified.yaml) |
| MiniMax H3 FL2VA | 40.07 | 基础 BPP | [MiniMax](physics-iq-verified/physics-iq-minimax-h3-verified.yaml) |
| Wan2.2 I2V A14B | 33.48 | 基础 BPP | [Wan](physics-iq-verified/physics-iq-verified.yaml) |
| LingBot-World 2.0 14B causal-fast | 28.37 | 基础 BPP | [LingBot](physics-iq-verified/physics-iq-lingbot-v2-verified.yaml) |
| Seedance 2.5 | 43.79 | 客户端基础 BPP | [Seedance](physics-iq-verified/physics-iq-seedance2.5-verified.yaml) |

分数为单次运行参考值，重跑可能波动；Seedance 的服务端行为由 API 提供方决定。

#### 选择模型并运行

先完成 [数据与环境准备](../docs/zh/benchmarks/physics-iq.md)。
`PHYSICS_IQ_ENV` 在下列命令中使用评分环境的绝对目录；命令在主环境中执行。

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
export WORLDAAKIT_MODELS=/path/to/models
export PHYSICS_IQ_ENV=/path/to/physics-iq-environment
```

Cosmos 模型使用固定版本的 `cosmos-framework`（`cf5d68c00d97ccd2480a2320ed652b92dec63102`），
并准备所选权重、Wan2.2 VAE 与音频 tokenizer；源码和权重需保留版本元数据。

```bash
export COSMOS3_REPO=/path/to/cosmos-framework
export COSMOS3_ENV=/path/to/cosmos-environment
export COSMOS_WAN_VAE_PATH=/path/to/Wan2.2_VAE.pth
export COSMOS_AVAE_DIR=/path/to/sound_tokenizer
export GENERATION_GPUS=0,1,2,3
bash examples/physics-iq-verified/run_cosmos3_super.sh
```

各模型有独立脚本和对应 YAML。脚本默认从 `WORLDAAKIT_MODELS` 下选择同名权重目录，
其他位置的权重通过表中的 checkpoint 变量指定。Cosmos 的三个脚本共用上面的环境变量，
自动选择各自权重；Super/Edge 自动准备并校验扩写文本，Nano 不读取扩写文本。
Edge/Nano 可设置 `GENERATION_GPUS=0` 使用单卡。下载脚本固定 NVIDIA
资产 commit `c3e4354c96cc8c9c311babc93b51edc6fea43fb9` 和 SHA-256；已有文件只校验，不覆盖。
Super/Edge 使用同一份扩写正面文本，负面文本策略分别固定在各自配置中。Nano 使用基础 BPP，
无需下载扩写资产。三者均保留原始 121 帧输出，另外导出丢弃条件首帧的 120 帧、24 FPS 评分视频，
不改变运动速度。FFmpeg 需支持 `libopenh264`；必要时用 `VIDEO_FFMPEG`、`VIDEO_FFPROBE` 指定绝对路径。

在仓库根目录选择对应脚本运行：

| 模型 | 启动脚本（使用 `bash`） | 模型环境变量 | 可选权重路径覆盖 |
|---|---|---|---|
| Cosmos3 Super I2V | [run_cosmos3_super.sh](physics-iq-verified/run_cosmos3_super.sh) | 上述 Cosmos 环境变量 | `COSMOS3_SUPER_CHECKPOINT` |
| Cosmos3 Edge | [run_cosmos3_edge.sh](physics-iq-verified/run_cosmos3_edge.sh) | 上述 Cosmos 环境变量 | `COSMOS3_EDGE_CHECKPOINT` |
| Cosmos3 Nano | [run_cosmos3_nano.sh](physics-iq-verified/run_cosmos3_nano.sh) | 上述 Cosmos 环境变量 | `COSMOS3_NANO_CHECKPOINT` |
| Wan2.2 | [run_wan22.sh](physics-iq-verified/run_wan22.sh) | `WAN22_ENV` | `WAN22_CHECKPOINT` |
| MiniMax H3 | [run_minimax_h3.sh](physics-iq-verified/run_minimax_h3.sh) | `MINIMAX_H3_ENV`、`MINIMAX_BASE_URL`（已启动的 SGLang 0.5.20 FL2VA 服务） | `MINIMAX_CHECKPOINT` |
| LingBot-World 2.0 | [run_lingbot_world_v2.sh](physics-iq-verified/run_lingbot_world_v2.sh) | `LINGBOT_REPO`、`LINGBOT_ENV`；需要 8 张 GPU | `LINGBOT_CHECKPOINT` |
| Seedance 2.5 | [run_seedance25.sh](physics-iq-verified/run_seedance25.sh) | `SEEDANCE_BASE_URL`、`SEEDANCE_API_KEY`、`CONFIRM_PAID_GENERATION=1`；会产生 API 费用 | 无本地权重 |

所有入口依次执行框架的 `setup`、`doctor`、`run`，生成后自动评分；保留输出目录可续跑。
不需要在外层再运行 `torchrun`。各模型结果使用独立目录，配置变化后重新匹配缓存。
`prompt_setting: bpp` 始终是基础 BPP；`frozen_expanded` 才读取 `prompt_file`，必须同时提供
`prompt_sha256`。资产按完整样本名称匹配，不依赖 JSON 顺序；缺项、重复或校验失败会停止运行。

### 其他视频生成样例

以下配置使用本地 `wan2.2-ti2v-5b`（Diffusers 后端），生成与评分均按样本分配到 8 张 GPU。
每张卡加载独立模型，需能容纳单个模型；各评测单元依次执行。

| 配置 | 输入 / 评测范围 | `--test` 视频数 |
|---|---|---:|
| [worldmodelbench.yaml](worldmodelbench/worldmodelbench_wan2.2-5b.yaml) | T2V、首帧 I2V，各 350 条 | 各 8 条，共 16 |
| [phyground.yaml](phyground/phyground_wan2.2-5b.yaml) | 首帧 I2V，250 条 | 8 |
| [vbench2.yaml](vbench2/vbench2_wan2.2-5b.yaml) | VBench 2.0 全部 18 维 | 37 |

VBench2 的所有模型示例统一使用原始英文提示词。下载与运行命令见 [VBench 2.0](../docs/zh/benchmarks/vbench2.md#数据)。

### 准备

在仓库根目录、主环境 `worldaakit-core` 中执行命令。先按
[environments](../docs/zh/environments.md)准备模型与裁判环境，再设置实际环境名和权重根目录：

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

`WORLDAAKIT_MODELS` 使用绝对路径，目录结构按 YAML 中的组织名 / 模型名组织；已有资产位于其他位置时，
直接修改对应路径。YAML 支持 `${VAR}` 和 `${VAR:-default}`；后者在变量未设置或为空时使用默认值。
未提供默认值的变量需提前设置。`GENERATION_GPUS` 与 `JUDGE_GPU` 均为 GPU ID 列表。

数据放在 `$WORLDAAKIT_DATA` 下的以下位置，也可修改各配置的 `benchmark.options.data`。
YAML 的相对路径相对于配置文件：

```text
$WORLDAAKIT_DATA/
├── worldmodelbench/
│   ├── worldmodelbench.json          # 完整 350 条记录
│   └── ...                         # JSON 中 first_frame 指向的全部图片
├── phyground/
│   ├── prompts/phyground.json       # 完整 250 条记录
│   └── first_images/
└── vbench2/
    ├── VBench2_full_info.json
    └── prompts/
```

评分代码随包分发，不需要任何官方仓库 checkout。
裁判在各 benchmark 的 `options.judge` 中配置。PhyJudge 的 `merged` 是
由 base + LoRA 合并生成的缓存目录，需可写。
VBench2 的 `anatomy_data_root` 需要 YOLO-World 的 `data/texts/` 资源，
`instance_model_root` 下还需 `Qwen/Qwen2.5-VL-3B-Instruct` 基座权重。

### 检查和运行

将 `CONFIG` 改为上表任意配置。先检查兼容性，再准备并检查依赖，最后运行小样本。
`setup` 会准备运行依赖并锁定配置，PhyGround 首次运行会合并裁判权重；需预留缓存空间。

```bash
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
worldaakit suite plan --config "$CONFIG" --test
worldaakit suite setup --config "$CONFIG" --test
worldaakit suite doctor --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight

# 全量运行：移除 --test。
worldaakit suite run --config "$CONFIG" --preflight
```

结果写入各 YAML 的 `output_dir`，支持沿用相同配置续跑。`--test` 只调整样本选择，
保持模型的帧数、分辨率和步数。WorldModelBench / PhyGround 测试模式仍要求完整数据清单。

三个配置显式使用 Wan2.2-5B 原生推理参数：121 帧、24 FPS、50 steps、CFG 5、
flow-UniPC / shift 5；T2V 为 1280×704，I2V 按首帧比例与 901120 像素面积预算确定尺寸。
其他模型的配置和比较口径见[生成类评测](../docs/zh/generation.md)。

VBench2 示例使用原始 prompt。普通维度每条 prompt 在 Seedance 2.5 生成 1 条，在本地模型各生成 3 条；Diversity 均生成 20 条。
`--test` 在普通 17 维各取首个 prompt 的 1 条视频，Diversity 取首个 prompt 的完整 20 条，
共 37 条；不能再用 `limit: 8` 截断。若官方前置条件过滤后某个维度缺分，
则不输出不完整的类别分或总分。报告分数时请同时记录采样配置。

### 换用 Seedance 2.5

[PhyGround](phyground/phyground-seedance.yaml) 和 [WorldModelBench](worldmodelbench/worldmodelbench-seedance.yaml)
的 Seedance 2.5 示例在每个生成入口设置 `model.options.concurrency: 5`。密钥通过 `.env` 或环境变量提供，见 [Seedance 说明](../docs/zh/models/seedance25.md)。

以下命令以 PhyGround 为例。

```bash
CONFIG=examples/phyground/phyground-seedance.yaml
worldaakit suite plan --config "$CONFIG" --test --skip-score

# 下面才会提交付费生成任务；重复执行可续跑，已接受的任务不会重复提交。
worldaakit suite run --config "$CONFIG" --test --skip-score

# 全部生成完成后，把 output_dir 复制到有裁判 GPU 的机器，检查并评分。
worldaakit suite doctor --config "$CONFIG" --test --score-from outputs/phyground-seedance
worldaakit suite run --config "$CONFIG" --test --score-from outputs/phyground-seedance
```

单次运行的新任务上限用模型选项 `max_new_tasks` 控制。评分机使用本机裁判路径对应的配置；
详见[分阶段运行](../docs/zh/phased-evaluation.md)。

### Physics-IQ Verified

[physics-iq-verified.yaml](physics-iq-verified/physics-iq-verified.yaml) 使用内置 Wan2.2-I2V-A14B
官方后端及内置评分器，评测 Verified。此目录集中保存 Verified 的 YAML、启动和下载脚本。准备
[Wan 与 Physics-IQ 环境](../docs/zh/environments.md)，并设置：

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
export WAN22_CHECKPOINT=/path/to/Wan2.2-I2V-A14B
export WAN22_ENV=worldaakit-wan
export PHYSICS_IQ_ENV=worldaakit-physics-iq
export GENERATION_GPUS=0,1,2,3,4,5,6,7
```

数据资产目录为 `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified/`，目录内保留官方
`split-videos/` 和 `switch-frames/` 结构。描述 CSV 已随包发布，无需设置
`WAN22_REPO`、`PHYSICS_IQ_REPO` 或 `PHYSICS_IQ_DESCRIPTIONS`。
资产不在默认位置时，在 YAML 中显式设置 benchmark 的 `data`。

可先用 [physics-iq-verified-smoke.yaml](physics-iq-verified/physics-iq-verified-smoke.yaml) 跑一条样本检查生成及覆盖率记录；
该配置跳过官方完整评分，结果带有子集标记。正式比较应按
[生成类评测](../docs/zh/generation.md#评分口径)
记录完整覆盖率、多次运行的均值和标准差。

## T1 世界基础理解

九项示例默认评测各自的完整数据集划分。先准备[模型权重](../docs/zh/benchmarks/README.md#edge-基础权重)，再从 `WorldAAKit/` 根目录运行。需要小样本检查时，在 `suite run` 命令中加 `--test`。

各目录的 `cosmos3-edge.yaml` 使用 `chat` 端点，从 `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge` 加载权重。默认使用 0–7 号卡做数据并行，每卡一个模型副本。单卡运行时将 `gpus` 改为 `[0]`。保留 `environment: worldaakit-core` 或指定其他推理环境，以便框架启动独立进程。

CV-Bench 的 Edge 示例使用 `benchmark-v2`。如果输出目录中已有旧提示词的预测，首次切换时加 `--no-cache` 重新生成。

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
| VLABench 非交互技能序列 | [vlabench-static/cosmos3-edge.yaml](vlabench-static/cosmos3-edge.yaml) |
| VSI-Bench | [vsi-bench/cosmos3-edge.yaml](vsi-bench/cosmos3-edge.yaml) |

各项的数据和评分规则见 [Benchmark 手册](../docs/zh/benchmarks/README.md)。九项 T1 任务的配置与采样方法见[世界基础理解](../docs/zh/understanding.md#统一比例子集)。
