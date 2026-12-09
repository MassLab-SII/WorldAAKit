# WorldModelBench

**T2 世界生成与未来预测** · `worldmodelbench-t2v` · `worldmodelbench-i2v` · 文生视频与首帧图生视频 · 评测指令遵循、常识与物理合理性

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页说明 benchmark 的数据、裁判环境与评分权重。被测模型的配置见[生成模型](../generation.md#生成模型)。

## 简介

WorldModelBench 提供 350 条样本，覆盖 7 个应用领域、56 个子领域。T2V 和 I2V 共用这批场景，每个入口各生成 350 条视频。VILA-EWM 对每条视频回答 8 个问题，评分时从用户放置在 `$WORLDAAKIT_DATA/worldmodelbench/` 下的固定版本上游 `evaluation.py` 读取官方问题模板。[论文](https://arxiv.org/abs/2502.20694) · [官方代码 `00b7aa1`](https://github.com/WorldModelBench-Team/WorldModelBench/tree/00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf)

| 类别 | 每条视频的问题数 | 评分内容 |
|---|---:|---|
| 指令遵循 | 1 | 对象与动作是否正确、是否达到指令描述的目标，计 0–3 分 |
| 常识 | 2 | 画面质量、时序一致性，每项 0 或 1 分 |
| 物理合理性 | 5 | 牛顿运动、物体形变、流体运动、物体穿透和重力，每项 0 或 1 分 |

## 入口

| Benchmark ID | 端点 | 协议 | 生成模型的输入 |
|---|---|---|---|
| `worldmodelbench-t2v` | `t2v` | `generation.text_to_video` | 将首帧描述 `text_first_frame` 与指令 `text_instruction` 用空格拼成 prompt |
| `worldmodelbench-i2v` | `i2v` | `generation.image_text_to_video` | `first_frame` 指向的首帧图像，以及以 `text_instruction` 为内容的 prompt |

两个入口都输出一个视频，默认裁判为 `vila-ewm-qwen2-1.5b`，评分环境为 `worldaakit-worldmodelbench`。两个入口的 benchmark 版本均为 `00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf+roles1`。

常用选项位于 `benchmark.options`。

| 选项 | 默认值 | 说明 |
|---|---|---|
| `data` | `$WORLDAAKIT_DATA/worldmodelbench` | 两个入口共用的数据根目录 |
| `limit` | 每个入口全量 350 条 | 按清单顺序取前 N 条，suite 的 `--test` 在每个入口取前 8 条 |

裁判环境、GPU 和权重路径位于 `benchmark.options.judge.options`。环境配置见[环境](#环境)，权重选项见[评分权重](#评分权重)。

## 数据

从[官方数据集](https://huggingface.co/datasets/Efficient-Large-Model/worldmodelbench)下载样本清单与首帧。

```bash
hf download Efficient-Large-Model/worldmodelbench --repo-type dataset \
  --include 'worldmodelbench.json' 'images/*' \
  --local-dir "$WORLDAAKIT_DATA/worldmodelbench"
curl -fsSL https://raw.githubusercontent.com/WorldModelBench-Team/WorldModelBench/00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf/evaluation.py \
  -o "$WORLDAAKIT_DATA/worldmodelbench/evaluation.py"
```

```text
worldaakit_data/worldmodelbench/
├── worldmodelbench.json    # 350 条记录，含场景类别、首帧描述、指令与首帧路径
├── evaluation.py           # 固定版本上游 evaluation.py（评分时校验 SHA-256 并读取裁判模板）
└── images/                 # 保留清单中 first_frame 指向的相对路径
```

两个入口都会先校验完整清单及全部 350 张首帧，再应用 `limit`。因此只跑 T2V 或小样本时也要下载 `images/`。

## 环境

WorldModelBench 使用 VILA-EWM 对生成的视频评分。安装需要 Linux x86_64、Git 和 Conda。评分节点还需要 NVIDIA GPU 和支持 CUDA 12.1 的驱动。

在仓库根目录执行以下命令，创建独立的评分环境 `worldaakit-worldmodelbench`。该环境使用 [NVILA 提交 `36f6adc`](https://github.com/NVlabs/VILA/tree/36f6adcd11a10be1580caeb7e647e1b6f8517f89)。

```bash
(
  set -e
  [[ -f pyproject.toml && -d src/worldaakit ]] || { echo "请先进入 WorldAAKit/ 目录" >&2; exit 1; }
  conda create -y -n worldaakit-worldmodelbench python=3.10 pip
  judge_python() { conda run --no-capture-output -n worldaakit-worldmodelbench python "$@"; }
  vila() { judge_python -m pip "$@"; }
  vila install 'setuptools<70' wheel packaging numpy==1.26.4
  vila install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
  vila install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
  vila install --no-build-isolation deepspeed==0.9.5
  vila install -e 'git+https://github.com/NVlabs/VILA.git@36f6adcd11a10be1580caeb7e647e1b6f8517f89#egg=vila' \
    peft==0.13.2 'pyarrow<21' protobuf==3.20.3 -e .
  vila install triton==3.1.0
  judge_python -c 'import cv2, decord, flash_attn, worldaakit, llava; from llava.model.builder import load_pretrained_model; from pathlib import Path; assert (Path(llava.__file__).parent / "model/language_model/chat_templates/qwen2.jinja").is_file()'
)
```

最后一条命令检查 VILA 能否导入，以及 Qwen2 对话模板是否存在。下载[裁判权重](#评分权重)后，在 GPU 节点运行[小样本评测](#例子)验证视频评分。

### 已知的 `pip check` 提示

- Torch 2.3.0 声明依赖 Triton 2.3.0。评分环境使用 Triton 3.1.0，以提供 VILA 导入时需要的 `libdevice`。见 [VILA 上游安装脚本](https://github.com/NVlabs/VILA/blob/36f6adcd11a10be1580caeb7e647e1b6f8517f89/environment_setup.sh)。
- 在 Python 3.10 下，`pip check` 可能报告 decord 0.6.0 与平台不兼容，原因是其 Linux wheel 的内部标签与文件名不一致。见 [decord #356](https://github.com/dmlc/decord/issues/356)。

## 评分权重

T2V 与 I2V 共用一份 VILA-EWM 权重。裁判选项 `checkpoint` 的默认位置为 `$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b`。

```bash
hf download Efficient-Large-Model/vila-ewm-qwen2-1.5b \
  --local-dir "$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b"
```

保留完整权重目录，`--preflight` 会检查 `llm/`、`vision_tower/` 和 `mm_projector/` 下的 `config.json`。

## 例子

示例配置位于 [`examples/worldmodelbench/`](../../../examples/worldmodelbench/)。YAML 中的相对路径相对于配置文件所在目录。

| 配置 | 被测模型 | 规模 | 产出 |
|---|---|---|---|
| [worldmodelbench_wan2.2-5b.yaml](../../../examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml) | Wan2.2-TI2V-5B（本地 GPU） | T2V、I2V 各 350 条 | 每个入口各自的三类评分与总分 |
| [worldmodelbench-seedance.yaml](../../../examples/worldmodelbench/worldmodelbench-seedance.yaml) | [Seedance 2.5 API](../models/seedance25.md) | T2V、I2V 各 350 条 | 同上 |

使用 Wan 时，将 `WAN22_ENV` 设为已安装 Wan Diffusers 依赖的环境。使用 Seedance 2.5 时，在 `.env` 中填写 `SEEDANCE_API_KEY`，两个入口都采用服务端默认视频时长。两种配置均使用本地 VILA-EWM 评分。

```bash
export WAN22_ENV=worldaakit-core GENERATION_GPUS=0
export WORLDMODELBENCH_ENV=worldaakit-worldmodelbench JUDGE_GPU=0
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
# CONFIG=examples/worldmodelbench/worldmodelbench-seedance.yaml   # 使用 Seedance 2.5 时取消此行注释

worldaakit suite plan --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight   # 每个入口前 8 条，共 16 条
worldaakit suite run --config "$CONFIG" --preflight          # 每个入口 350 条，共 700 条
```

## 结果

### 分开推理与评分

使用同一份配置和相同的样本选择。生成节点运行到 `predict` 后，把输出的整个 suite 运行目录放到评分节点可读的位置。评分命令的 `--score-from` 指向该次运行目录。

```bash
worldaakit suite run --config "$CONFIG" --test --skip-score --preflight
# 在评分节点设置 INFER_RUN 为上一步打印的运行目录
worldaakit suite run --config "$CONFIG" --test --score-from "$INFER_RUN" --preflight
```

Wan Diffusers 的提示词预处理使用 `ftfy`，由项目的 `hf` extra 安装在 `WAN22_ENV`。VILA 的 `decord`、`llava` 和 `flash_attn` 则安装在 `WORLDMODELBENCH_ENV`。已有环境可将这两个变量直接设为各自的 Python 解释器绝对路径。

### 读取分数

每个入口各自生成 `scorecard.json` 和 `result.json`。在 `metrics` 下，各问题先对该入口已评分的视频取均值，再汇总。

| 指标 | 范围 | 计算方式 |
|---|---|---|
| `instruction_following` | 0–3 | 指令遵循分的均值 |
| `common_sense.total` | 0–2 | `common_sense.frame` 与 `common_sense.temporal` 两项之和 |
| `physics_adherence.total` | 0–5 | 五项物理分数之和。各字段以 `physics_adherence.` 开头，后缀分别为 `newton`、`deformation`、`fluid`、`penetration`、`gravity` |
| `total` | 0–10 | `instruction_following + common_sense.total + physics_adherence.total` |
| `coverage` | 0–1 | 该入口已评分的视频数除以 350 |

每个运行单元的 `official/<Benchmark ID>/raw.json` 保存逐条裁判回答（`preds`）和解析后的分数（`accs`），同目录的 `summary.json` 保存该入口的汇总指标。
