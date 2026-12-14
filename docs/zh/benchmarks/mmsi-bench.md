# MMSI-Bench

**T1 世界基础理解** · `mmsi-bench` · 多图空间推理

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

模型按题目给定顺序比较多个视角，推断跨图物体与空间关系。1,000 题共引用 2,550 个图片位置，包含 1,987 张不同图片。 [官方项目](https://github.com/InternRobotics/MMSI-Bench) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/mmsi_bench/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `mmsi-bench` |
| 固定版本 | 数据 `ec7c92bfaf77`，上游代码 `13e58a2b8b30` |
| 输入协议 | `chat[image, interleaved, multi_image]` |
| 默认 split | `test`，1,000 题 |
| 最小样本 | 首道多图题，含该题全部图片 |

`mmsi_score_protocol` 默认 `author_regex_v2`，另可选历史口径 `legacy_author_regex_v1` 或 `nvidia_release_rule_v1`。`prompt_style: benchmark-v2` 可选 benchmark 提示词，其中要求将选项字母放在反引号内。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/RunsenXu/MMSI-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.mmsi_bench.data "$action"
done
```

默认根目录为 `worldaakit_data/mmsi-bench/`。准备脚本从 `MMSI_Bench.parquet` 导出有序图像和私有答案。图片位于 `data/media/images/`，题目与答案位于 `data/manifests/`。

## 例子

[示例 YAML](../../../examples/mmsi-bench/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/mmsi-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

`accuracy`、`by_question_type`、`by_difficulty` 均报告选择题准确率（%）。默认使用作者正则抽取答案，结果中的 `mmsi_llm_fallback_performed` 为 `false`。

在 `outputs/<运行目录>/cells/<模型 ID>--mmsi-bench/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
