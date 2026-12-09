# Python API 与协议参考

接入从 `worldaakit` 公共 API、`worldaakit.protocols` 和自己的 backend 开始。
`_engine` 是框架内部实现，插件无需导入它。下面给出使用入口与对象职责，完整插件示例见
[接入模型](adding-a-model.md)和[接入 Benchmark](adding-a-benchmark.md)。

## 在 Python 中运行评测

```python
from worldaakit import EvaluationRunner

runner = EvaluationRunner(
    model="mock",
    benchmark="mock",
    output_dir="outputs/python-mock",
    benchmark_options={"limit": 1},
)
decision = runner.plan()
assert decision.status == "runnable"
scorecard = runner.run()
assert scorecard["success"]
assert scorecard["metrics"]["exact_match"] == 1.0
print(runner.run_dir)
```

常用构造参数：

| 参数 | 含义 |
|---|---|
| `model` / `benchmark` | 注册 ID，必填 |
| `protocol` | 共享契约名，省略时自动匹配 |
| `display_name` | 结果中区分权重或配置的可选显示名 |
| `endpoint` | 可选模型端点名，省略时自动匹配 |
| `model_options` / `benchmark_options` | 两侧选项 mapping |
| `parameters` | 用户显式逐请求参数 |
| `output_dir` | 输出与默认历史根目录 |
| `reuse_results` | 默认 True，False 对应禁用缓存 |
| `stop_after` | 截断到指定阶段 |
| `predictions_from` | 模型阶段只从该历史目录复用 |
| `registry` | 自定义注册表，通常使用默认发现 |

方法为 `plan()`、`setup()`、`doctor()`、`run()`。`run()` 返回 scorecard mapping，
详细评分结果写入运行目录的 `result.json`。直接使用 Python API 时，不会自动加载 CLI 的 `.env`，
需要时显式调用 `worldaakit.cli.load_env()`。设置逻辑根目录可用环境变量或
`worldaakit.paths.configure(data_root=..., models_root=...)`。

## Suite API

```python
from worldaakit.suite import SuiteRunner, load_suite

config = load_suite("examples/mock/suite.yaml", test_mode=True)
runner = SuiteRunner(config)
report = runner.run()
assert report["success"]
print(report["cells"])
```

`load_suite(path, test_mode=False, registry=None)` 解析相对路径、变量、矩阵和子集。
`SuiteRunner` 支持 `reuse_results`、`stop_after`、`predictions_from`，方法同样为 plan/setup/doctor/run。
配置对象与加载规则见 [`suite.py`](../../src/worldaakit/suite.py)。

## 检查注册对象

```python
from worldaakit.registry import Registry

registry = Registry.discover(strict=True)
model_type = registry.model("mock")
benchmark_type = registry.benchmark("mock")
print(model_type.spec().to_dict())
print(benchmark_type.spec().to_dict())
print(model_type.option_schema())
```

Registry 发现入口，不在发现阶段加载 GPU 权重。仓外插件通过 Python entry point 注册，
详见两份接入指南。运行环境也必须能导入对应插件包。

## Adapter 生命周期

| 类/方法 | 职责 |
|---|---|
| `ModelAdapter.start(context)` | 连接服务或加载后端，覆盖时调用 `super().start(context)` |
| `ModelAdapter.predict(request)` | 一次请求，返回端口名 → 值/Artifact 的 mapping 或 bundle |
| `ModelAdapter.predict_many(requests)` | 可选批量推理 |
| `ModelAdapter.reset(session_id)` | 有状态端点每个 episode 的复位 |
| `ModelAdapter.close()` | 释放模型与原生服务 |
| `AsyncModelAdapter.submit/poll/collect` | 原生异步任务的提交、查询与取回，交给共享驱动恢复 |
| `BenchmarkAdapter.cases(context)` | 产生唯一 ID 的 Case，把私有答案留在 targets |
| `BenchmarkAdapter.evaluate(cases, predictions, context)` | 返回 `EvaluationResult` 或指标 mapping |
| `BenchmarkAdapter.turns(case, context)` | 逐轮 yield 输入，接收模型 bundle，最终返回 episode 产物 |
| `BenchmarkAdapter.rollout(case, model, context)` | 自己组织搜索、规划、仿真或官方 harness |

模型必须把原生输出转换为所声明的端口语义。Benchmark 不导入模型、不检查模型名称，不加载被测权重。
多轮状态、`Excluded/Deferred`、异步 Operation 和官方 harness 的实际实现见接入指南。

## 核心对象

| 公共对象 | 主要信息 | 使用位置 |
|---|---|---|
| `Artifact` | `type_id`、inline `data` 或文件 `uri`、metadata、摘要 | 输入输出的值 |
| `Port` | 类型、semantic、required/multiple、schema、constraints | 声明能力与需求 |
| `Case` | `id`、inputs、私有 targets、parameters、metadata | Benchmark 的单个样本 |
| `Request` | case_id、endpoint、inputs、parameters、outputs、turn | 模型收到的请求，不含 targets |
| `ArtifactBundle` | case_id、命名 outputs、metadata/provenance | 预测或 episode 产物 |
| `Endpoint` | protocol、输入输出、参数、constraints、stateful | 模型的一项能力 |
| `EvaluationResult` | metrics、samples、artifacts、metadata | Benchmark 评分结果 |
| `Operation` | id、state、submitted_at、metadata | 提交和恢复 API 任务 |
| `Option` | 类型、默认值、path、scope、required、description | 用户配置声明 |
| `Runtime` | 环境、依赖、固定源码、资产、执行拓扑 | 模型或 Benchmark 的执行声明 |
| `Protocol` | 全局名称、输入输出、执行语义与可选标志 | 模型与 benchmark 共用的契约 |

`Artifact.value("core.text", "hello")` 包装 inline 值，`Artifact.file("core.video", path)` 包装文件。
模型直接返回 Path 时，框架按声明端口转换并记录文件，目标类型与数据形状必须匹配。
源码入口：[`contracts`](../../src/worldaakit/contracts)、[`options.py`](../../src/worldaakit/options.py)、
[`runtime.py`](../../src/worldaakit/runtime.py)。

## 共享协议

`?` 表示可选，`[]` 表示多个。实际端口 schema 以 [`protocols`](../../src/worldaakit/protocols/__init__.py) 为准。

| 常量 | protocol | 输入 → 输出 |
|---|---|---|
| `GENERATION_TEXT_TO_IMAGE` | `generation.text_to_image` | prompt → image |
| `GENERATION_TEXT_TO_VIDEO` | `generation.text_to_video` | prompt → video |
| `GENERATION_IMAGE_TEXT_TO_VIDEO` | `generation.image_text_to_video` | image + prompt → video |
| `GENERATION_ACTION_TO_VIDEO` | `generation.action_to_video` | image + {space, steps} + prompt? → video |
| `GENERATION_CAMERA_TO_VIDEO` | `generation.camera_to_video` | image + camera + prompt? → video |
| `GENERATION_IMAGE_TEXT_TO_IMAGE` | `generation.image_text_to_image` | image + instruction + references[]? → image |
| `GENERATION_VIDEO_TEXT_TO_VIDEO` | `generation.video_text_to_video` | video + instruction → video |
| `GENERATION_VIDEO_TEXT_REFERENCE_TO_VIDEO` | `generation.video_text_reference_to_video` | video + instruction + references[] → video |
| `GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT` | `generation.worldolympiad.chunked_rollout` | `chunks` → `video` + `timestamps` |
| `CHAT` | `chat` | 有序消息及媒体 → assistant 消息。工具和用量等能力由标志声明 |
| `SERVICE_OPENAI_CHAT_COMPLETIONS` | `service.openai_chat_completions` | 官方 harness 直接调用兼容服务 |

机器人契约以 `robot.<环境>.<动作>` 命名。模型与 benchmark 引用同一份观测、动作和执行语义定义。完整名单见[内置目录](catalog.md)。

## RunContext：运行中可做什么

| API | 用途 |
|---|---|
| `context.work_dir` | 当前 adapter / episode 的工作目录 |
| `context.output_path(request, filename)` | 生成该请求的输出路径 |
| `context.child(path)` | 使用独立工作目录的子 context |
| `context.state_dir(name)` | 输出根目录下可跨运行恢复的状态目录 |
| `context.protocol` | 当前绑定的契约名 |
| `context.log(message)` | 运行日志 |
| `context.report_progress(completed, total, ...)` | 累计进度，可用 source 区分分片 |
| `context.call(function, payload, runtime=...)` | 在声明环境中执行自己的评分函数 |
| `context.command(argv, runtime=..., python=...)` | 运行原生 CLI |
| `context.start_process(...)` | 启动有生命周期管理的后端进程 |

被测模型句柄通过 `invoke(inputs, parameters=..., turn=...)`、`invoke_many(...)` 调用，
模型端点信息从 `model.endpoint` 读取。`model.serve()` 暴露给原生 harness 的本机通道，客户端用
`worldaakit.api.channel.connect(url)` 访问。详细签名见 [`context.py`](../../src/worldaakit/context.py)。

## Runtime 与 Option 的声明原则

运行环境、导入、源码、资产和执行方式统一写入 `Runtime`，避免插件自行复刻 worker 调度。
模型选项默认进入 predict 身份，Benchmark 选项默认进入 cases 身份。评分专用选项用
`scope="evaluate"`，只影响执行位置或速度的选项用 `scope="runtime"`。

结果相关行为变化要提升 adapter `version`。通用约束、阶段缓存和输出证据详见[核心概念](concepts.md)。
