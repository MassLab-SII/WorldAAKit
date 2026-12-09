# 快速开始：无 GPU 评测

本教程使用内置 `mock` 模型和 Benchmark，跑通样本读取、预测、评分、缓存与分阶段运行。
先完成[安装](installation.md)，所有命令在仓库根目录执行。

## 1. 看看框架发现了什么

```bash
worldaakit catalog list --kind models
worldaakit catalog show --model mock
worldaakit catalog show --benchmark mock
```

`catalog show` 输出 JSON：`spec` 是协议和端口，`options` 列出可配置项及默认值，
`documentation` 解释适配器，`source` 给出注册来源。mock 的协议为 `demo.echo`：
模型收到 `prompt`，返回同样的 `answer`，Benchmark 将它与私有答案做精确匹配。

## 2. 检查并运行一个组合

```bash
worldaakit plan --model mock --benchmark mock
worldaakit doctor --model mock --benchmark mock
worldaakit run --model mock --benchmark mock --output-dir outputs/quickstart
```

默认数据包含 `hello` 和 `world` 两个样本。最后一条命令的 JSON 应包含：

```json
{"success": true, "metrics": {"exact_match": 1.0}}
```

这只是输出中的关键字段。`run_dir` 是本次带时间戳的运行目录，其中 `scorecard.json` 提供阶段状态和指标，
`result.json` 保存评分结果，`artifacts/` 保存样本与预测，`evidence/` 保存运行证据。

## 3. 理解三类配置

给模型添加前缀会改变预测，从而改变得分：

```bash
worldaakit run --model mock --benchmark mock \
  --model-option 'prefix="answer:"' \
  --benchmark-option limit=1 \
  --output-dir outputs/quickstart-prefix
```

此时模型输出 `answer:hello`，而正确答案仍是 `hello`，`exact_match` 为 `0.0`（换用独立输出目录以避免按样本续跑复用第 2 步的缓存预测）。
`prefix` 属于**模型选项**，`limit` 属于**Benchmark 选项**。真实生成模型的 seed、steps 等属于
**请求参数**，用 `--parameter` 传递。mock 没有这些生成参数。

## 4. 使用自己的小数据集

在 `WorldAAKit/` 创建 `my-samples.json`：

```json
[
  {"id": "one", "prompt": "open the door", "answer": "open the door"},
  {"id": "two", "prompt": "turn left", "answer": "turn left"}
]
```

运行：

```bash
worldaakit run --model mock --benchmark mock \
  --benchmark-option dataset=./my-samples.json \
  --output-dir outputs/my-mock
```

`prompt` 发给模型，`answer` 留在 Benchmark 侧。两条正确预测应得到 `exact_match: 1.0`。
样本 ID 应唯一，真实任务还会校验输入输出端口与产物类型。

## 5. 运行一份 suite

仓库已提供可直接运行的配置：

```bash
worldaakit suite plan --config examples/mock/suite.yaml
worldaakit suite run --config examples/mock/suite.yaml
```

这份配置的 `dataset: ./mock_samples.json` 相对 **YAML 文件所在目录**，
`output_dir: ../../outputs` 对应 `WorldAAKit/outputs/`。suite 下每个组合称为 cell，
本例只有一个 cell。终端返回 suite 汇总和 cell 的实际运行目录。

需要调试子集时使用 `worldaakit suite run --config examples/mock/suite.yaml --test`。
`--test` 默认把每个 Benchmark 限定到至多 8 条，特殊分组任务可以保留更大的完整组。

## 6. 观察缓存

重复第 2 步的 `run` 命令，仍使用 `outputs/quickstart`。每次会创建一个新运行目录，
但相同阶段可复用历史成功记录。在 `scorecard.json` 的 `stages` 中检查状态和 `cache` 字段。
需要完整重算时：

```bash
worldaakit run --model mock --benchmark mock \
  --output-dir outputs/quickstart --no-cache
```

改变 `prefix` 或数据会产生不同身份，改变输出根目录则不会默认搜索原来的历史。
具体规则见[输出、缓存与结果解读](results.md)。

## 7. 先预测，再评分

```bash
worldaakit run --model mock --benchmark mock \
  --output-dir outputs/mock-generation --skip-score

worldaakit run --model mock --benchmark mock \
  --output-dir outputs/mock-scoring --score-from outputs/mock-generation
```

第一条只生成预测，尚无最终评分。第二条复用预测、执行评分，应得到 `exact_match: 1.0`。
`--score-from` 找不到完全匹配的预测时会失败。两边的模型选项、参数和样本必须一致。

接下来用[第一次真实评测](first-evaluation.md)准备 GPU 与裁判，或阅读
[Suite 与配置](configuration.md)把单个命令写成评测矩阵。
