# CV-Bench

**T1 世界基础理解** · `cv-bench` · 图像二维与三维视觉理解

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

2D 部分评测计数和空间关系，涵盖 ADE20K、COCO 两种来源。3D 部分使用 Omni3D 图像评测深度与距离。模型接收图像、题干和选项，输出选项字母。 [官方项目](https://github.com/cambrian-mllm/cambrian) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/cv_bench/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `cv-bench` |
| 固定版本 | 数据 `bc284db50d03` |
| 输入协议 | `chat[image, interleaved]` |
| 默认 split | `test`，2,638 题（2D 1,438，3D 1,200） |
| 最小样本 | 第一道图像选择题 |

`split` 可选 `test`、`2D` 或 `3D`。`choice_score_protocol` 默认 `explicit_final_choice_v2`，从最终回答提取字母。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/nyu-visionx/CV-Bench)

```bash
python -m worldaakit.benchmarks._backends.cv_bench.data download
```

默认根目录为 `worldaakit_data/cv-bench/`。`download/test_2d.parquet` 和 `download/test_3d.parquet` 可直接作为输入。首次运行仅展开所选问题的图像。已有 `configs/benchmark.json` 的目录自动使用清单。

## 例子

[示例 YAML](../../../examples/cv-bench/cosmos3-edge.yaml) 使用 `prompt_style: benchmark-v2` 评测测试集全部 2,638 题。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/cv-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

`accuracy` 是全部所选问题的准确率（%），按 `type`、`task`、`source` 报告分组值。三个来源均有样本时，`official_combined_accuracy` 按 `(ADE20K + COCO) / 4 + Omni3D / 2` 计算。

在 `outputs/<运行目录>/cells/<模型 ID>--cv-bench/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
