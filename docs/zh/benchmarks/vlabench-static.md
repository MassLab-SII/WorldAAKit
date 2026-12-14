# VLABench 非交互技能序列

**T1 世界基础理解** · `vlabench-static`

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

模型根据场景原图、编号图和语言指令输出含技能名称与参数的 `skill_sequence`，按预测序列与参考标注的匹配程度评分。六个维度覆盖常识、复杂任务、数学与技术、物理规律、语义和空间理解。 [官方项目](https://github.com/OpenMOSS/VLABench) · [数据与固定版本](../../../src/worldaakit/benchmarks/_backends/vlabench_static/resources.json)

## 入口

| 项目 | 设置 |
|---|---|
| Benchmark ID | `vlabench-static` |
| 固定版本 | 数据 `b432f0c69ec0`，上游代码 `cf588fe60c0c` |
| 输入协议 | `chat[image, interleaved, multi_image]` |
| 默认发布版本 | `vlm_evaluation_v1.0`，6 个维度，4,500 个 episode |
| 最小样本 | 第一个 episode 的原图、编号图与指令 |

评分选项 `scoring_protocol` 默认 `vlabench-four-metrics-string-entity-ids-v2`，历史评分可指定 `upstream-v1`。

## 模型与环境

示例在 `worldaakit-core` 中运行 `cosmos3-edge`，默认使用 0–7 号卡，每卡一个副本。单卡运行时设置 `gpus: [0]`。下载 `nvidia/Cosmos3-Edge`，并在推理环境中安装 `hf` extra（Transformers ≥ 5.17.0）。[权重下载与 Transformers 兼容性检查](README.md#edge-基础权重)

## 数据

准备脚本按固定版本下载数据。[官方发布](https://huggingface.co/datasets/VLABench/vlm_evaluation_v1.0)

```bash
for action in download prepare validate; do
  python -m worldaakit.benchmarks._backends.vlabench_static.data "$action"
done
```

默认根目录为 `worldaakit_data/vlabench-static/`。保留 `dataset/vlm_evaluation_v1.0/<维度>/<任务>/<样本>/`。每个样本包含 `input/input.png`、`input/input_mask.png`、`input/instruction.txt` 和私有参考 `output/operation_sequence.json`。加载时会检查完整 4,500 个 episode。

## 例子

[示例 YAML](../../../examples/vlabench-static/cosmos3-edge.yaml) 默认评测全部 4,500 个 episode。在 `suite run` 命令中加 `--test` 可先跑小样本。

```bash
CONFIG=examples/vlabench-static/cosmos3-edge.yaml
worldaakit suite plan --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

## 结果

评分器使用 NetworkX 比较技能依赖关系。`total_score` 由技能匹配 40%、实体匹配 40%、技能与实体联合匹配 10%、精确匹配 10% 组成。无效计划计 0。结果同时给出每个分项和维度分，覆盖六维时另给 `dimension_macro`。

在 `outputs/<运行目录>/cells/<模型 ID>--vlabench-static/result.json` 查看指标，`scorecard.json` 记录各阶段状态。
