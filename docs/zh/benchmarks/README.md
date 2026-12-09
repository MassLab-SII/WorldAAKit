# Benchmark 运行手册

每个 benchmark 一篇文档，协议、子集和模型适配变体在同页说明。完整注册 ID 与选项见[集成目录](../catalog.md)。

本目录为每个 Benchmark 提供独立手册，包含官方数据源与固定版本、下载与校验命令、运行示例和评分口径。

## 按任务查找

T1–T4 表示四种任务。归类单位是具有明确输入、主要交付和评分目标的评测协议。空间、物理、因果和记忆等能力可以跨类分析，例如同一室内环境既能用来评识别答案（T1），也能用来评是否到达目标（T4）。下表按官网条目列出对应的运行手册。[WorldAA Benchmark 目录](https://worldaa.sii.sh.cn/catalog)

| WorldAA 任务 | 评测对象 | 运行手册 |
|---|---|---|
| **T1 世界基础理解** | 从已有或主动获取的观测中识别对象、推断关系或回答问题。 | [Video-MME-v2](video-mme-v2.md) · [PhysBench](physbench.md) · [CV-Bench](cv-bench.md) · [EmbSpatial-Bench](embspatial-bench.md) · [PIO（S1/S2 视觉定位）](pio.md) · [CLEVRER](clevrer.md) · [MMSI-Bench](mmsi-bench.md) · [VSI-Bench](vsi-bench.md) · [VLABench 非交互技能序列](vlabench-static.md) |
| **T2 世界生成与未来预测** | 根据描述、首帧、历史观测或结构条件生成图像、视频、三维或未来状态，输入中没有明确的外部动作干预。 | [VBench 2.0（T2V 整榜）](vbench2.md) · [WorldModelBench](worldmodelbench.md) · [PhyGround](phyground.md) · [Physics-IQ（I2V）](physics-iq.md) |
| **T3 交互式世界响应** | 给定操作、动作或相机控制，评估模型生成的世界变化。 | [StEvo-Bench](stevo.md) · [WBench](wbench.md) · [EWMBench](ewmbench.md) · [DreamGen Bench](dreamgenbench.md) · [WorldOlympiad](worldolympiad.md) · [RBench](rbench.md) · [World-in-World](world-in-world.md) |
| **T4 动作推断、规划与应用效用** | 根据观测与目标推断动作、制定计划，评估执行结果或下游收益。 | [VidMan（CALVIN 执行）](vidman-calvin.md) · [LIBERO](libero.md) · [RoboTwin 2.0](robotwin2.md) · [RoboDojo / Sim](robodojo.md) |

使用 [Mock](mock.md) 可自检安装与评分流程。

## 公共准备

按[安装指南](../installation.md)准备主环境，以下命令均在仓库根目录执行：

```bash
conda activate worldaakit-core
python -m pip install -e .
python -m pip install -U huggingface-hub
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
mkdir -p "$WORLDAAKIT_DATA" "$WORLDAAKIT_MODELS"
```

两个 `worldaakit paths` 命令读取 shell、项目 `.env` 或内置默认值，把实际目录传给后续的 `hf download`、`git clone` 等命令。默认数据目录为 `worldaakit_data/`，权重目录为 `worldaakit_models/`。
YAML 与下载命令使用相同的根目录名称。更换共享盘和指定单项资产的方式见[路径配置](../configuration.md#路径与变量展开)。
受限资源先取得访问权限并执行 `hf auth login`。正式比较需记录数据、权重版本与评测参数。

主环境默认提供各静态问答与规划任务的数据准备和评分依赖。World-in-World 的额外依赖见其手册。

## Edge 基础权重

生成与问答示例共用完整 HF snapshot：

```bash
hf download nvidia/Cosmos3-Edge --local-dir "$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge"
```

保留配置、processor、tokenizer、索引及全部权重目录。LIBERO 动作策略使用[专用权重](libero.md#模型下载)。

九项静态问答（Video-MME-v2、PhysBench、CV-Bench、EmbSpatial-Bench、PIO、CLEVRER、MMSI-Bench、VSI-Bench、VLABench）的示例都使用本地问答模型 `cosmos3-edge`，需要 CUDA GPU。在运行示例的 Python 环境中安装：

```bash
python -m pip install -e '.[hf]' 'transformers>=5.17.0'
```

`[hf]` 只设了 Transformers 下限，已装旧版本时不会自动升级，因此显式要求 `>=5.17.0`。再确认 Transformers 能识别下载的权重，以下检查只读取配置：

```bash
python - <<'PY'
import os
from pathlib import Path
from transformers import AutoConfig, Cosmos3EdgeForConditionalGeneration

checkpoint = Path(os.environ["WORLDAAKIT_MODELS"]) / "nvidia/Cosmos3-Edge"
config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
assert Cosmos3EdgeForConditionalGeneration.__name__ in config.architectures
print(config.model_type)
PY
```

实测可用的 Transformers 版本为 `5.17.0`，上述命令输出 `cosmos3_edge`。

## Edge 生成环境

`cosmos3-edge` 使用独立 Linux/CUDA 环境，提供 `t2i`、`t2v`、`i2v` 端点：

```bash
conda create -n worldaakit-cosmos3 python=3.12 -y
conda run -n worldaakit-cosmos3 python -m pip install -e '.[hf]'
conda run -n worldaakit-cosmos3 python -m pip install \
  'diffusers @ git+https://github.com/huggingface/diffusers.git' av
```

Diffusers 需提供 `Cosmos3OmniPipeline` 并支持 Edge 的 native flow schedule，`--preflight` 会检查。
生成示例通常为 480×832、81 帧、16 FPS、20 步，用于小样本验证。

## Edge chat 服务环境

RoboProbe 等需要单独部署服务时，可准备以下环境。

```bash
conda create -n worldaakit-edge-service python=3.12 -y
conda run -n worldaakit-edge-service python -m pip install -U vllm
```

服务环境需支持当前 Edge 权重，各 benchmark 页面给出启动参数。需要工具调用时，还须配置兼容的工具 parser。

## 运行与结果

先准备数据、权重和环境，涉及固定源码时执行 `setup`，再以 `--preflight` 检查并运行。
结果见输出目录的 `scorecard.json`、`result.json` 与逐样本产物。
多数入门示例使用小样本。正式评测按各页说明恢复完整数据、采样次数与评分协议。
