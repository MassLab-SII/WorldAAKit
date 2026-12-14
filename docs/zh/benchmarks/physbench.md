# PhysBench

**T1 世界基础理解** · `physbench` · 图像与视频物理理解

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

公开数据覆盖物体属性、关系、场景和动力学。`physbench` 按原始题号关联公开答案，排除 24 道标签异常题，部分题目同时引用图像与视频。[官方项目](https://github.com/physical-superintelligence-lab/PhysBench) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/physbench/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `physbench` |
| 固定版本 | 数据 `478fd93da8ec`，上游代码 `a7eadc4da554` |
| 输入协议 | `chat[frame_labels, image, interleaved, multi_image, video]` |
| 默认 split | `full`，9,978 题（val 199，test 9,779） |
| 最小样本 | 第一道有效题目及其全部媒体 |

`split` 可选 `full`、`val` 或 `test`。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/USC-PSI-Lab/PhysBench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.physbench.data "$action"
done
```

默认根目录为 `worldaakit_data/physbench/`。`configs/curation_policy.json` 记录排除规则，`data/source/answers.json` 保留官方答案及分组，`data/manifests/full.*.jsonl` 记录题目与私有标签。

## 例子

[示例 YAML](../../../examples/physbench/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/physbench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

主指标 `metrics.official_accuracy` 按官方读答规则统计正确率（%），`official_domain_metrics`、`official_subtype_metrics`、`official_ability_metrics` 和 `official_mode_metrics` 提供分组结果。完整公开有效集的分母是 9,978。

在 `outputs/<运行目录>/cells/<模型 ID>--physbench/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
