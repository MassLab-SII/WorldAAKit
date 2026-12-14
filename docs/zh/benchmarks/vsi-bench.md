# VSI-Bench

**T1 世界基础理解** · `vsi-bench` · 视频空间理解与数值估计

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

模型观看室内场景视频，回答物体计数、大小、距离、方向、出现顺序和路线等问题。选择题输出选项，数值题输出一个数。 [官方项目](https://github.com/vision-x-nyu/thinking-in-space) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/vsi_bench/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `vsi-bench` |
| 固定版本 | 数据 `bdcadb3fea44`，上游代码 `51e089c3ae69` |
| 输入协议 | `chat[frame_labels, interleaved, video]` |
| 默认 split | `full`，288 个场景视频，5,130 题 |
| 最小样本 | 首道题目及其场景视频 |

`split: debiased` 取 2,362 题，`split: pruned` 取 2,768 题。默认 `vsi_score_protocol` 为 `nvidia_source_10pt_le`，另可选 `official_code_11pt_le`（官方代码 11 个阈值）或 `paper_formula_10pt_lt`。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.vsi_bench.data "$action"
done
```

默认根目录为 `worldaakit_data/vsi-bench/`。`data/media/videos/<dataset>/<scene>.mp4` 存放场景视频，`data/manifests/full.*.jsonl` 保存完整题集。两个子集通过同一清单的 `pruned` 字段筛选。

## 例子

[示例 YAML](../../../examples/vsi-bench/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/vsi-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

选择题按字母匹配，数值题按默认源码口径在 0.50 至 0.95 的 10 个阈值上计算平均相对准确率，包含边界。真值为 0 时按绝对误差判定。覆盖全部题型时先合并方向难度，再汇总八任务宏平均。子集题型不齐时读 `per_type`。

在 `outputs/<运行目录>/cells/<模型 ID>--vsi-bench/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
