# EmbSpatial-Bench

**T1 世界基础理解** · `embspatial-bench` · 具身视角空间关系问答

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

模型根据单张室内场景图和问题判断物体的相对位置。准备数据时将作者的零基选项编号转换为答案字母，原始选项顺序用于推理。 [官方项目](https://github.com/mengfeidu/EmbSpatial-Bench) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/embspatial_bench/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `embspatial-bench` |
| 固定版本 | 数据 `e2733cacf0f2` |
| 输入协议 | `chat[image, interleaved]` |
| 默认 split | `test`，3,640 道公开评测题 |
| 最小样本 | 首道空间关系题 |

`choice_score_protocol` 默认 `explicit_final_choice_v2`。`sample_ratio` 以问题为单位采样，`sample_seed` 默认 2024。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/Phineas476/EmbSpatial-Bench)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.embspatial_bench.data "$action"
done
```

默认根目录为 `worldaakit_data/embspatial-bench/`。`data/source/embspatial_bench.json` 保存官方发布，图片从其中解码到 `data/media/images/`。`data/manifests/test.*.jsonl` 保存题目与独立答案。

## 例子

[示例 YAML](../../../examples/embspatial-bench/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/embspatial-bench/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

`accuracy` 是正确选项占所选题目的百分比。`by_relation` 和 `by_data_source` 同时给出题数与准确率，可检查同一空间关系在不同来源上的表现。

在 `outputs/<运行目录>/cells/<模型 ID>--embspatial-bench/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
