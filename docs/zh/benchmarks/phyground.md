# PhyGround

**T2 世界生成与未来预测** · `phyground` · 首帧图生视频 · PhyJudge-9B 按 3 项通用指标与 13 条物理规律评测视频

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页说明 benchmark 的数据、裁判环境与评分权重。被测模型的配置见[生成模型](../generation.md#生成模型)。

## 简介

PhyGround 提供 250 条英文 prompt，每条配有一张首帧图像，并标注场景中适用的 2–4 条物理规律。裁判先评估视频与提示词的语义对齐（SA）、物理过程的时序合理性（PTV）和物体持续性（persistence），再针对该样本标注的规律逐项打分。评分提示词、判据与解析规则随 WorldAAKit 分发。[论文](https://arxiv.org/abs/2605.10806) · [官方代码 `222c774`](https://github.com/NU-World-Model-Embodied-AI/PhyGround/tree/222c77403e30f7fa1b663834379cac1d5122fc42)

| 物理领域 | 评估的规律 |
|---|---|
| 固体力学（`solid_body`） | 重力、惯性、动量、不可穿透性、碰撞、材料性质 |
| 流体力学（`fluid`） | 浮力、液面变化、流体运动、边界相互作用、流体连续性 |
| 光学（`optical`） | 反射、阴影 |

## 入口

| 项目 | 内容 |
|---|---|
| Benchmark ID | `phyground` |
| 协议 | `generation.image_text_to_video`（`i2v`），输入 `prompt` 和首帧 `image`，输出一个视频 |
| 默认裁判 | `phyjudge-9b`，复用 `worldaakit-core`，按需安装 `vllm` extra |
| 版本 | `222c77403e30f7fa1b663834379cac1d5122fc42+roles1` |

常用选项位于 `benchmark.options`。

| 选项 | 默认值 | 说明 |
|---|---|---|
| `data` | `$WORLDAAKIT_DATA/phyground` | 包含 prompt 清单与首帧的数据根目录 |
| `limit` | 全量 250 条 | 按清单顺序取前 N 条，suite 的 `--test` 取前 8 条 |
| `prompt_config` | `subq+human.yaml` | 裁判使用的官方评分提示词模板 |
| `max_tokens` | `1024` | 裁判回答每个问题时最多生成的 token 数 |

裁判环境、GPU 和权重路径位于 `benchmark.options.judge.options`。环境配置见[环境](#环境)，权重选项见[评分权重](#评分权重)。

## 数据

从[官方数据集](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground)下载 prompt 与首帧。

```bash
hf download NU-World-Model-Embodied-AI/phyground --repo-type dataset \
  --include 'prompts/phyground.json' 'first_images/*' \
  --local-dir "$WORLDAAKIT_DATA/phyground"
```

```text
worldaakit_data/phyground/
├── prompts/phyground.json        # 250 条记录，含 prompt、id_stem 和 physical_laws
└── first_images/<id_stem>.jpg    # 与记录按文件名一一对应
```

小样本运行也会校验完整的 250 条记录。生成器只接收 prompt 和对应首帧，`physical_laws` 供裁判选题。

## 环境

PhyJudge 用 FFmpeg 在 CPU 上缩放视频、以 `libx264` 转码，再由 vLLM 在 GPU 上推理。按[主环境安装指南](../installation.md#安装主环境)准备 FFmpeg。在 Linux + NVIDIA GPU 上，直接给已有 core 补齐评分依赖，不必新建环境：

```bash
conda activate worldaakit-core
ffmpeg -hide_banner -encoders | grep -w libx264
python -m pip install --dry-run -e '.[vllm]' json-repair
# 确认与已有模型依赖兼容后：
python -m pip install -e '.[vllm]' json-repair
python -m pip check
```

只跑裁判不需要 Diffusers，同一环境运行 Wan 生成器时再加 `hf`。如果 vLLM 要替换其他模型必须保留的 Torch/CUDA 构建，不要执行上面的实际安装命令：在兼容的裁判环境安装本项目的 `vllm` extra 和带 `libx264` 的 FFmpeg，再设置 `PHYGROUND_ENV`（或 `judge.options.environment`）。`json-repair` 用于 benchmark 解析裁判回答，分环境时留在运行 benchmark 的 core 中。`JUDGE_GPU` 指定评分 GPU。框架在评分时启动 vLLM 服务，示例关闭 thinking。

## 评分权重

| 资产 | 裁判选项 | 示例位置（`$WORLDAAKIT_MODELS/` 下） |
|---|---|---|
| Qwen3.5-9B 基座 | `checkpoint` | `Qwen/Qwen3.5-9B` |
| PhyJudge-9B LoRA | `lora` | `NU-World-Model-Embodied-AI/phyjudge-9B` |
| 首次评分时生成的合并权重 | `merged` | `NU-World-Model-Embodied-AI/phyjudge-9B-merged` |

基座与 LoRA 按默认路径下载。下载命令固定到 [LoRA 权重版本 `98222e4`](https://huggingface.co/NU-World-Model-Embodied-AI/phyjudge-9B/tree/98222e46ff1d87f1bd91fb750f1964503f29c6f5)。

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir "$WORLDAAKIT_MODELS/Qwen/Qwen3.5-9B"

hf download NU-World-Model-Embodied-AI/phyjudge-9B \
  --revision 98222e46ff1d87f1bd91fb750f1964503f29c6f5 \
  --local-dir "$WORLDAAKIT_MODELS/NU-World-Model-Embodied-AI/phyjudge-9B"
```

suite 示例将合并权重写到表中的 `merged` 目录，需预留约 18 GB 可写空间。相同输入可复用合并结果。省略 `merged` 时使用用户缓存目录。

## 例子

示例配置位于 [`examples/phyground/`](../../../examples/phyground/)。YAML 中的相对路径相对于配置文件所在目录。

| 配置 | 被测模型 | 规模 | 产出 |
|---|---|---|---|
| [phyground_wan2.2-5b.yaml](../../../examples/phyground/phyground_wan2.2-5b.yaml) | Wan2.2-TI2V-5B（本地 GPU） | I2V 250 条 | 每条视频的通用指标、物理规律评分及汇总分 |
| [phyground-seedance.yaml](../../../examples/phyground/phyground-seedance.yaml) | [Seedance 2.5 API](../models/seedance25.md) | I2V 250 条 | 同上 |

Wan 默认也使用 core。如已另装 Wan Diffusers 环境，可设置 `WAN22_ENV`。使用 Seedance 2.5 时，在 `.env` 中填写 `SEEDANCE_API_KEY`，视频时长采用服务端默认值。两种配置均使用本地 PhyJudge-9B 评分。

```bash
export GENERATION_GPUS=0 JUDGE_GPU=0
CONFIG=examples/phyground/phyground_wan2.2-5b.yaml
# CONFIG=examples/phyground/phyground-seedance.yaml   # 使用 Seedance 2.5 时取消此行注释

worldaakit suite plan --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight   # 前 8 条
worldaakit suite run --config "$CONFIG" --preflight          # 全部 250 条
```

## 结果

每个运行单元的 `scorecard.json` 与 `result.json` 在 `metrics` 下记录以下指标。`overall` 是 PhyJudge 的自动评分，论文主榜采用人工评分。

| 指标 | 范围 | 计算方式 |
|---|---|---|
| `sa`、`ptv`、`persistence`、`general` | 1–5 | 前三项分别对视频取均值，`general` 是三项的等权均值 |
| `solid_body`、`fluid`、`optical` | 1–5 | 各领域内所有有效「视频–规律」评分的均值，仅输出有有效评分的领域 |
| `physics` | 1–5 | 所有有效「视频–规律」评分的均值，排除协议指定的例外和裁判标记为 `not_observed` 的项 |
| `overall` | 1–5 | `0.5 × general + 0.5 × physics` |
| `coverage`、`physics_coverage` | 0–1 | 前者为已评视频数除以 250，后者为有效规律评分数占协议纳入的「视频–规律」对数的比例 |

逐条回答、解析结果与评分理由见 `official/phyground/scores/raw.json`，汇总指标见同目录的 `summary.json`。
