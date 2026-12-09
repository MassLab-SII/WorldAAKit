# 命令行参考

安装后的命令为 `worldaakit`，等价入口为 `python -m worldaakit`。本页对应
[`cli.py`](../../src/worldaakit/cli.py) 的当前参数，随时可用 `--help` 查看本机版本。

## 命令总览

```text
worldaakit [--env-file PATH] COMMAND
  plan / setup / doctor / run       单个 model × Benchmark
  suite plan/setup/doctor/run       YAML 中的组合
  catalog list/show/matrix/docs     发现、查看、匹配和生成集成目录
  paths data/models                 打印本机生效的数据或权重根目录
  serve                            提供 WorldAAKit 模型服务
  new model/benchmark               生成接入骨架
```

```bash
worldaakit --help
worldaakit run --help
worldaakit suite run --help
worldaakit serve --help
```

## 全局参数

`--env-file PATH` 指定包含路径和密钥等配置的环境文件，写在子命令之前。省略时只尝试当前目录的 `.env`。
显式指定的文件不存在会报错。已有环境变量优先。

```bash
worldaakit --env-file /secure/eval.env run --model mock --benchmark mock
```

## 单个组合：plan / setup / doctor / run

```bash
worldaakit plan --model mock --benchmark mock
worldaakit setup --model mock --benchmark mock
worldaakit doctor --model mock --benchmark mock
worldaakit run --model mock --benchmark mock
```

四条命令共享：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model ID` | 必填 | 注册模型 ID |
| `--benchmark ID` | 必填 | 注册 Benchmark ID |
| `--protocol NAME` | 自动匹配 | 多份契约匹配时选择其中一份 |
| `--display-name NAME` | 模型 ID | 在结果中标识这份权重或配置 |
| `--output-dir DIR` | `outputs` | 输出与历史搜索根目录，相对当前工作目录 |
| `--model-option KEY=VALUE` | 空 | 可重复，模型选项 |
| `--benchmark-option KEY=VALUE` | 空 | 可重复，Benchmark 选项 |
| `--parameter KEY=VALUE` | 空 | 可重复，逐请求参数 |
| `--data-root DIR` | `WORLDAAKIT_DATA` 或 `./worldaakit_data` | 数据根目录 |
| `--models-root DIR` | `WORLDAAKIT_MODELS` 或 `./worldaakit_models` | 权重根目录 |
| `--skip-score` | 关闭 | 完成推理或闭环仿真，跳过最终评分 |
| `--score-from DIR` | 无 | 从指定目录复用预测并只执行评分 |

`run` 额外支持 `--no-cache`（全部重算）和 `--preflight`（运行前检查整个计划的依赖）。
单个组合不接受 `--test`，用 Benchmark 的 `limit` 或专题定义的子集选项。

`plan` 输出兼容性、原因与阶段，`setup` 执行声明的准备操作，`doctor` 检查依赖，`run` 执行计划。
这些命令可在输出根目录中保存对应记录。

## Suite：plan / setup / doctor / run

```bash
worldaakit suite plan --config examples/mock/suite.yaml --test
worldaakit suite setup --config examples/mock/suite.yaml --test
worldaakit suite doctor --config examples/mock/suite.yaml --test
worldaakit suite run --config examples/mock/suite.yaml --test --preflight
```

| 参数 | 说明 |
|---|---|
| `--config PATH` | 必填，suite YAML |
| `--test` | 调用每个 Benchmark 的子集策略，通常最多 8 个样本 |
| `--data-root DIR` / `--models-root DIR` | 覆盖 YAML 的根目录 |
| `--skip-score` / `--score-from DIR` | 分阶段执行与评分 |
| `--no-cache` | 仅 `suite run`，禁用历史复用 |
| `--preflight` | 仅 `suite run`，执行前检查整套依赖 |

suite 的模型选项、请求参数和输出目录写在 YAML 中，没有额外的 `--model-option`、`--parameter`
或 `--output-dir` 覆盖入口。完整格式见[配置](configuration.md)。

## Catalog

```bash
worldaakit catalog list --kind all
worldaakit catalog matrix
worldaakit catalog list --kind models --json
worldaakit catalog list --kind benchmarks --json
worldaakit catalog show --model wan2.2-ti2v-5b
worldaakit catalog show --benchmark vbench2
worldaakit catalog docs [--lang {en,zh,all}] [--output PATH]
```

`--kind` 可选 `models`、`benchmarks`、`all`，默认 `all`。`--json` 输出注册目录 JSON。
目录列出每个模型实现和每个 benchmark 接受的契约，`catalog matrix` 列出每对组合匹配的契约。同一条目的多个注册 ID 共用条目名与 T 标签。例如 WorldModelBench 的 T2V 和 I2V 都属于 T2。框架扩展和自检的官网条目名为 `null`。
`show` 必须且只能选择 `--model` / `--benchmark` 之一，输出 spec、说明、选项和来源。
`docs` 生成目录 Markdown（默认同时更新 `docs/en/catalog.md` 与 `docs/zh/catalog.md`；传入 `--lang en|zh` 可单语言生成并配合 `--output` 指定路径）。

## Serve

```bash
worldaakit serve --model mock --host 127.0.0.1 --port 8000
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model ID` | 必填 | 被服务的模型 |
| `--protocol NAME` | 自动匹配 | 模型实现多份契约时指定要服务的契约 |
| `--model-option KEY=VALUE` | 空 | 可重复，服务器侧的模型选项 |
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8000` | 监听端口 |
| `--output-dir` | `outputs` | 服务任务、文件与日志根目录 |
| `--api-key-env NAME` | 无 | bearer token 的环境变量名，对外监听必填 |
| `--batch-size` | `8` | 队列任务合批上限 |
| `--data-root` / `--models-root` | 对应环境变量 | 服务器路径根目录 |

客户端使用**原模型 ID**，在模型选项里写 `endpoint_url`。服务身份核验、HTTP 接口与有状态策略约束见
[服务化](serving.md)。

## New

```bash
worldaakit new model my-model --protocol TEXT_TO_IMAGE
worldaakit new benchmark my-benchmark --protocol TEXT_TO_IMAGE --judge
worldaakit new model my-policy --harness
worldaakit new benchmark my-simulator --harness
```

`new KIND ID` 的 KIND 为 `model` 或 `benchmark`。`--protocol` 和 `--harness` 互斥，
两者都不写时默认生成 `TEXT_TO_VIDEO` 骨架。`--judge` 用于自带评分后端的 Benchmark。
`--output PATH` 可以选择文件或目录，否则写入项目模型/Benchmark 入口目录。
插件包定义的契约可以写成 `--protocol my_package.contracts:MY_CONTRACT`。

## 退出码与输出

| 退出码 | 含义 |
|---|---|
| `0` | 命令按其成功规则完成 |
| `1` | 执行/依赖失败，或单个 plan 为不兼容/阻塞 |
| `2` | 参数解析错误，或 CLI 捕获的异常 |
| `130` | 用户取消 |

主要 JSON 写 stdout，运行进度与诊断通常写 stderr。可分别保存：

```bash
worldaakit run --model mock --benchmark mock > run-output.json 2> run-progress.log
```

suite 的 `summary` 给出总组合数、适用数与跳过数。全部组合不适用时，`status` 为 `not_applicable`，退出码为 1。存在适用组合时，plan 的成功表示已完成规划，具体就绪状态见每个 cell。run 另外报告完成数与失败数，任一适用组合阻塞或失败都会让运行返回失败。
