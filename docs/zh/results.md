# 输出、缓存与结果解读

## 找到本次结果

单个 `worldaakit run` 的终端 JSON 含 `run_dir`，每次创建新的带时间戳目录。
suite 的结果结构如下，cell 的具体位置也写在汇总的 `cells[].run_dir`：

```text
<output_dir>/
├── .setup/                         # plan / setup / doctor 记录
├── .state/                         # 跨运行持久状态：API 回执、裁判调用、episode 等
└── <suite-name>-<时间>/
    ├── run.json                    # suite 运行汇总
    └── cells/<model>--<benchmark>/
        ├── scorecard.json
        ├── result.json             # evaluate 完成后生成
        ├── plan.json
        ├── artifacts/
        │   ├── cases.jsonl
        │   ├── predictions.jsonl
        │   ├── index.jsonl
        │   └── objects/            # 按内容寻址的输入/输出，保留扩展名
        ├── evidence/
        │   ├── provenance.json
        │   ├── events.jsonl
        │   ├── cache-index.json
        │   ├── stages/
        │   └── setup/
        └── logs/
```

不是每个阶段都产生所有文件，只执行到 `predict` 时没有最终评分 `result.json`。
各 adapter 还可能在自己的工作目录中保留原生输出。

## 先看状态，再看分数

| 文件/字段 | 回答的问题 |
|---|---|
| suite `run.json` 的 `cells` | 哪些组合完成、失败、不兼容或阻塞？ |
| `scorecard.success` | 本次计划内所有阶段是否成功？ |
| `scorecard.stopped_after` | 是否主动停在中间阶段？ |
| `scorecard.stages` | 哪个阶段执行、命中缓存或失败？ |
| `scorecard.cases` / `predictions` | 本次记录的样本和预测数量是多少？ |
| `result.metrics` | Benchmark 返回了哪些指标？ |
| `result.samples` / `metadata` | 逐样本判定、协议、裁判、覆盖率与诊断信息是什么？ |

在 `--skip-score` 模式下，`success: true` 表示生成阶段完成（尚未评分）。最终阶段状态与有效样本数以 `scorecard.json` 和 `result.json` 为准。

Benchmark 的指标各自解释，框架不计算跨 Benchmark 总分。例如 WorldModelBench 的 `total` 为 0–10，
Physics-IQ Verified 与 Original 使用不同计分口径，机器人成功率还需同时看任务与 episode 覆盖率。

## 覆盖率与可比较性

按 WorldAA 任务汇总时，逐项保留模型的精确版本、子协议、原生指标和分母。缺测标记为缺测，实际评分为零时记 0。任务视图、能力视图和 benchmark 视图可以引用同一份成绩，不同量纲的指标分别展示。例如 WorldModelBench 的 T2V 与 I2V 分别比较，VLABench 的非交互技能序列分数与机器人闭环成功率分别报告。声称世界模型带来下游增益时，还需给出数据、训练与控制预算匹配的基线。

生成 API 可能明确拒绝某些样本。允许缩小评分分母的排除会记录在
`result.metadata.generation_coverage`，包括选中、评分、拒绝、跳过、分组不完整的数量和原因。
全部样本被排除时不出分。

看分数时同时记录：选中子集、实际评分样本、完整组、数据版本、模型和裁判版本、生成设置、seed。
`--test`、审核后子集和完整官方协议的结果需要分别标注。机器人专题还会提供
`protocol_complete`、`official_comparable` 或 diagnostic 信息。

## 实验目录里的结果如何复用

普通运行把 `output_dir` 当作实验边界。同一模型、Benchmark 和端点续跑时，按样本 ID 复用已保存且有效的预测，只为缺失的样本生成结果。例如样本 A 已生成，随后修改 A 的提示词并加入 B，续跑会沿用 A 的预测，只生成 B。要比较新提示词，请为新实验指定独立的 `output_dir`。仅修改 suite 名称仍会从原输出目录续跑。

已有完整评分且评分输入可复用时，框架也沿用已有分数。从 `--test` 扩展到全量时，框架补齐缺失预测，并按本次样本集评分。

未完成的生成可以从已落盘的样本和 API 回执续跑。保留历史运行目录及 `.state/`。`scorecard.json` 的 `cache.source_run` 记录整阶段复用来源。需要按新设置重新生成或评分时，使用新的输出目录或显式传 `--no-cache`。付费 API 重算可能再次计费。

## 搬移与归档

**只评分或保留已完成结果：**复制整个运行目录，包括 `artifacts` 和 `evidence`。文件引用的输入和生成物
已进入内容寻址存储，读取历史时自动重定位。评分节点用 `--score-from` 指向该目录或包含它的根目录。

**继续未完成的 API 或仿真任务：**保留输出根目录及 `.state/`，部分模型的自定义 `cache_dir` 也要一起迁移。
完成阶段的交接物与未完成任务的持久状态作用不同，详见[分阶段运行](phased-evaluation.md)。
