# Video-MME-v2

**T1 世界基础理解** · `video-mme-v2` · 成组视频理解

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

每个视频对应四道有关联的选择题。除了逐题正确率，官方评分还检查同一片段内的回答是否一致，以及推理关系是否连贯。 [官方项目](https://github.com/MME-Benchmarks/Video-MME-v2) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/video_mme_v2/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `video-mme-v2` |
| 固定版本 | 数据 `31ca5db7bc5c`，上游代码 `28fc3bcfbd4d` |
| 输入协议 | `chat[frame_labels, interleaved, video]` |
| 默认 split | `test`，800 个视频，3,200 题 |
| 最小样本 | 首个视频及其 4 道题 |

按视频为单位采样。`selection` 可选 `full`、`canary` 或 `pilot`，后两者是固定子集。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/MME-Benchmarks/Video-MME-v2)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.video_mme_v2.data "$action"
done
```

默认根目录为 `worldaakit_data/video-mme-v2/`。保留 `data/source/test.parquet`，评分器用它恢复四题之间的组结构。视频在 `data/media/videos/`，每条记录通过视频 ID 关联到图像序列。

## 例子

[示例 YAML](../../../examples/video-mme-v2/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/video-mme-v2/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

`metrics.official_primary.avg_acc` 是逐题准确率（%），`metrics.official_primary.non_lin` 聚合完整四题组的官方非线性分数，`metrics.official_primary.consistency` 与 `metrics.official_primary.coherence` 对应相关性组与逻辑组（`metrics.official_primary.sensitivity.*` 是敏感性分析，不是主分）。四题不齐时仅报告逐题准确率 `metrics.question_accuracy`。

在 `outputs/<运行目录>/cells/<模型 ID>--video-mme-v2/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
