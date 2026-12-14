# PIO

**T1 世界基础理解** · `pio` · S1/S2 操作区域定位

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

给定图像与自然语言指令，模型定位一个目标框。S1/S2 共使用 214 张不同图像。模型提交一个框作为定位答案（只提交点会计为非法框），标注多边形仅供评分器计算参考框。S3 要求预测行动轨迹，属于 T4，当前 `pio` 入口只运行 S1/S2。 [官方项目](https://github.com/xavihart/PIO) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/pio/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `pio` |
| 固定版本 | 上游代码 `d66274a8c8a9` |
| 输入协议 | `chat[image, interleaved]` |
| 默认 split | `all`，500 道 S1/S2 定位题 |
| 最小样本 | 第一张任务图的一个目标框 |

`split` 可选 `all`、`s1`（229 题）或 `s2`（271 题）。`bbox_output_space` 默认 `per_axis_1000`，左上角为原点，每个轴归一化为 0–1000，提示词要求输出 `[{"bbox_2d":[x1,y1,x2,y2]}]`。也可选 `normalized`（提示词要求 `[x1,y1,x2,y2]`，取值 0–1）或 `pixels`（按像素坐标解析回答，提示词仍为 0–1 写法，仅用于模型自身输出像素框的情况）。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://github.com/xavihart/PIO)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.pio.data "$action"
done
```

默认根目录为 `worldaakit_data/pio/`。准备脚本从作者仓库下载 `s1s2.json` 和 `images_s1s2/`，恢复 `data/media/images/` 与 `data/manifests/`。

## 例子

[示例 YAML](../../../examples/pio/cosmos3-edge.yaml) 默认评测上述 split 的全部题目。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/pio/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

`mean_iou_normalized` 是全体样本归一化 IoU 的均值。评分时把预测框转换为像素坐标，与多边形的外接矩形比较，`human_error=0`。非法框计 0，计数见 `invalid_predictions`。`by_stage` 和 `by_subclass` 的 `score` 是均值乘以 100。

在 `outputs/<运行目录>/cells/<模型 ID>--pio/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
