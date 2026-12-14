# CLEVRER

**T1 世界基础理解** · `clevrer` · 物理事件与因果视频问答

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

模型观看合成物体运动视频，回答描述、解释、预测和反事实四类问题。描述题输出短答案，后三类要求逐选项判断 `correct` 或 `wrong`。 [官方项目](https://github.com/chuangg/CLEVRER) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/clevrer/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `clevrer` |
| 固定版本 | 上游代码 `98b842082ba4`，题目文件按 split 校验 SHA-256 |
| 输入协议 | `chat[frame_labels, interleaved, video]` |
| 默认 split | `validation`，5,000 个场景，76,368 题 |
| 最小样本 | 首个场景的全部问题 |

按场景采样。`selection: canary` 可选固定小集（32 个场景，仅适用于默认的 validation split），`split: train` 使用有标签的训练题。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://clevrer.csail.mit.edu/)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.clevrer.data "$action"
done
```

默认根目录为 `worldaakit_data/clevrer/`。`data/media/videos/validation/` 存放验证视频，`data/manifests/validation.*.jsonl` 存放题目和答案。`download` 会同时下载 train 与 validation 的题目和视频压缩包（视频约 12.4 GB 与 6.2 GB，来自 MIT 服务器），中途断开时脚本报错并删除不完整文件，重新执行即可，`prepare` 与 `validate` 也要求两个 split 的视频齐全。只想评 validation 时仍需完整下载。

## 例子

[示例 YAML](../../../examples/clevrer/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/clevrer/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

描述题按答案匹配计分。其余三类同时报告 `per_option` 和 `per_question` 准确率，一题所有选项都正确才计入后一项。`invalid_json_responses` 统计无法解析的选择题回答。

在 `outputs/<运行目录>/cells/<模型 ID>--clevrer/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
