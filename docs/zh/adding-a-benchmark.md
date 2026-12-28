# 接入 Benchmark

一个 benchmark 入口是 `src/worldaakit/benchmarks/<name>.py`，其中声明的公开 adapter 类被自动发现。一个入口可以声明
几个 ID 或评测口径。官方评分代码、harness 客户端、补丁、任务清单与数据放在同名目录 `benchmarks/_backends/<name>/`
（同族入口共用一个，如 `libero*.py` 共用 `_backends/libero/`），几个入口共用的工具在 `benchmarks/_shared/`。不需要改
注册表、来源清单或执行框架。benchmark 负责样本、评测协议、官方 harness、交互流程与评分。它只通过端口与语义
（[数据契约](concepts.md#数据契约)）认识模型，经统一句柄调用，不导入模型、不加载权重、不判断模型名称
（`tests/core/test_layering.py` 检查这一点）。入口顶层保持轻量（不导入 GPU 依赖）。

在 `docs/{en,zh}/benchmarks/` 为新入口写运行手册，记录它实际执行的子协议。收录在 WorldAA 的任务沿用官网分类，同一 Benchmark 的多个运行入口可在同一篇手册中分节说明。例如 World-in-World 统一列在 T3，识别、问答、导航和操作作为子任务展示。官网尚未收录的 benchmark 统一列入“框架扩展”，按用途介绍。官网收录后再标注对应的 T 类。[运行手册索引](benchmarks/README.md#按任务查找) · [官网目录](https://worldaa.sii.sh.cn/catalog)

官网收录后，在 adapter 上声明 `massworld_entry`（官网条目名），在 `tags` 中加入对应的一个 T 标签。多个实现可从该 benchmark 自己的基类继承这两项。框架扩展只填用途标签。运行 `worldaakit catalog docs` 更新生成的集成目录。

先核对官方输入、私有 GT、split、重复次数、seed、提示词、评分公式与单位，固定数据版本。
评分口径变化时提升 `version`。从骨架开始：

```bash
worldaakit new benchmark my-understanding --protocol chat           # T1 理解任务，写入 benchmarks/my_understanding.py
worldaakit new benchmark my-bench --protocol TEXT_TO_VIDEO --judge   # 生成类，自带评分后端
worldaakit new benchmark my-sim --harness                       # 官方 harness：HarnessBenchmark 骨架
```

上面的 `--judge` 命令生成入口 `benchmarks/my_bench.py` 和独立的 `benchmarks/_backends/my_bench/judge.py`。入口从 `cases.json` 每行读取私有评分标准 `rubric`。在生成的 `judge.py` 中修改 Qwen3-VL 推理、提示词和 YES/NO 解析，其他 benchmark 不受影响。

使用 `--output` 时，`_backends/` 位于入口文件所在目录，子目录名由 benchmark ID 转换而来。两个文件中任一已存在，命令都会停止并保留原文件。

## 最小示例

```python
from worldaakit import BenchmarkAdapter
from worldaakit.protocols import CHAT

class PhysicsUnderstanding(BenchmarkAdapter):
    id = "physics-understanding"
    protocol = CHAT.flags("image")
    outputs = {"message": CHAT.outputs["message"]}
    targets = {"answer": "core.text"}

    def cases(self, context):
        for row in self.apply_limit(self.dataset):
            content = [{"type": "image_url", "image_url": {"url": "image:0"}},
                       {"type": "text", "text": row["question"]}]
            yield self.case(row["id"], inputs={"messages": [{"role": "user", "content": content}],
                                               "images": [row["image"]]}, targets={"answer": row["answer"]})

    def evaluate(self, cases, predictions, context):
        correct = [p.outputs["message"].data["content"] == c.targets["answer"].data
                   for c, p in zip(cases, predictions, strict=True)]
        return {"accuracy": sum(correct) / len(correct)}
```

每份契约明确样本会发送的内容。多张图之间穿插文本时应声明 `multi_image` 和 `interleaved`，视频展开后的时间标签使用 `frame_labels`。不同配置的需求可以通过 `spec_for_options()` 表达。

## 路径与选项

- `options` 声明用户可配置的选项，未声明的选项会被拒绝。`Option(path=True, default="$WORLDAAKIT_DATA/...")` 声明路径，
  `self.path("data")` 读取：显式同名选项优先，其次默认值，都没有时报错并给出期望位置。`$WORLDAAKIT_DATA` 对应
  `WORLDAAKIT_DATA`（或 `--data-root`），`$WORLDAAKIT_MODELS` 对应 `WORLDAAKIT_MODELS`。原始数据保持只读。
- 选项的 `scope` 决定缓存身份：默认 `cases`（改变样本，下游全部重算）。`scope="evaluate"` 的选项
  （评分设置）变化时只重新评分，不重新生成。`scope="runtime"` 的选项（端口、显存比例等）只影响
  位置或速度，不进入缓存身份。裁判选项只影响评分阶段。
- `environment`、`gpu`、`limit`、超时与并发等公共选项由框架统一声明，adapter 不必重复。
- 用 `Option(str, choices=("full", "small"))` 限定可选值，用 `Option(int, minimum=1, maximum=100)` 限定整数范围（含两端）。
- `runtime = Runtime(...)` 描述**评分**环境（conda 环境、二进制、数据资产），写法同[接入模型](adding-a-model.md#隔离环境与多卡)。
  裁判的权重与环境由裁判模型自己声明。`cases()` 自己检查它读取的数据，这样评分节点不需要原始数据。

## 官方程序使用独立环境

用 `Runtime(isolate=False)` 让 adapter 留在主环境，通过 `context.command()` 执行官方程序。
官方环境只安装自己的依赖，可使用 Python 3.9，入口脚本不导入 WorldAAKit。

```python
from worldaakit import BenchmarkAdapter, Runtime


class OfficialBenchmark(BenchmarkAdapter):
    runtime = Runtime(environment="official-eval", isolate=False, imports=("official_scorer",))

    # 在 evaluate() 或 rollout() 中调用，entry 为官方脚本的绝对路径。
    def run_official(self, context, entry, predictions_path, workspace):
        context.command([str(entry), "--predictions", str(predictions_path)],
                        runtime=self.runtime_id, python=True, cwd=workspace, name="official-score")
```

用户用 `options.environment` 选择环境，`imports`、`checks` 只检查官方依赖。
额外源码目录写入 `Runtime.python_paths`，外部程序默认不继承核心的 `PYTHONPATH`。

复用官方 CLI。没有 CLI 时，在 backend 增加入口脚本，用 JSON 和文件交换输入输出，adapter 读取结果并包装为
`EvaluationResult`。常驻组件分别部署为服务，adapter 通过服务地址连接。示例见 [World-in-World](benchmarks/world-in-world.md)。

`context.call()` 使用框架 worker，目标环境仍要求 Python ≥3.10 并安装本项目。

## 裁判

把默认裁判、提示词、媒体预处理、推理参数、重试和答复解析放在各自的 `benchmarks/_backends/<name>/` 中。即使两个 benchmark 使用相同权重，也要让它们能独立调整采样和判分规则。框架负责会话、并发和缓存。

例如 [WorldModelBench 的裁判](../../src/worldaakit/benchmarks/_backends/worldmodelbench/judge.py) 在 `SCORERS` 中声明默认裁判及已有的备选项。[评测入口](../../src/worldaakit/benchmarks/worldmodelbench.py) 通过 `scorers = judge.SCORERS` 使用该声明，在 `evaluate()` 中调用本地评分逻辑。`benchmark.options.judge.model` 只接受该角色声明的 ID。

```yaml
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options: {checkpoint: /models/vila-ewm}
```

## 可选钩子

| 钩子 | 用途 |
|---|---|
| `case_files()` | 对可原地修改的题表或答案，返回名称到文件路径的映射。引擎按文件内容校验历史样本。固定发布的数据也可通过 adapter 版本管理。 |
| `case_requirements()` | 默认检查 `case_files()` 声明的路径。构造样本需要额外的 core 依赖或固定数据目录时可补充 `imports`、`paths`。评分自身需要的依赖由 `runtime` 声明。 |
| `test_options(options, sample_limit=8)` | `--test` 的子集，多样本分组任务应保留完整组 |
| `scoring_exclusions(cases, unavailable)` | 同组样本缺失时无法独立评分的成功样本及原因（如 VBench2 Diversity） |
| `finalize_result(result)` | 纯、幂等的报告派生步骤，对新评分与缓存评分都生效 |
| `validate_case(case)` / `validate_prediction(bundle)` | 额外的样本/预测检查 |

模型生成失败被明确排除时（如审核拒绝），框架只用成功样本评分，并在 `metadata.generation_coverage`
记录覆盖率与原因，全部被排除时不出分。

## 输入预处理

先判断预处理属于谁：官方协议规定的预处理（固定尺寸、裁剪）在 `cases()` 中完成，所有模型消费同一结果。
只是某个模型的输入要求，留给该模型的 adapter，benchmark 保留原始输入。`Port.constraints` 只声明兼容性，
不会自动 resize。预处理设置若改变样本，保持默认的 `cases` 作用域并记录在样本 metadata 中。

## 多轮交互：游戏、仿真与分块长视频

多轮协议是 benchmark 与模型之间的一段对话：benchmark 说第一句和最后一句。实现 `turns(case, context)`
生成器，默认计划变为 `cases → rollout → evaluate`。模型照常实现 `predict(request)`，每轮一次调用，
`request.turn` 从 0 计数（一次调用的 benchmark 为 `None`）。

```python
from worldaakit import Artifact, BenchmarkAdapter


class CounterBenchmark(BenchmarkAdapter):
    id = "counter"
    version = "1"
    protocol = "control.counter"
    inputs = {"observation": "core.state"}
    outputs = {"action": {"type": "core.action", "schema": {"enum": [0, 1]}}}
    rollout_outputs = {"reached": "core.number?"}      # episode 产物；episode_trace 自动附带

    def cases(self, context):
        yield self.case("episode-0", inputs={"observation": 0}, parameters={"horizon": 10})

    def turns(self, case, context):
        position = case.inputs["observation"].data
        while position < 3:
            action = yield {"observation": Artifact.value("core.state", position)}
            position += action.outputs["action"].data
        return {"reached": position}

    def evaluate(self, cases, predictions, context):
        traces = [bundle.outputs["episode_trace"] for bundle in predictions]
        return {"success": sum(trace.metadata["terminated"] for trace in traces) / len(cases)}
```

- `yield` 本轮输入，按本 benchmark 的输入端口命名，收到的 `ArtifactBundle` 按本 benchmark 的输出端口命名。
  框架按绑定改名、构造 `Request`、按端口 schema 校验动作（校验失败时 benchmark 收不到该轮）。
- `return` 的 mapping 是 episode 的评分产物，用 `rollout_outputs` 声明端口，`None` 时只有 `episode_trace`。
- 到达 `case.parameters["horizon"]` 或选项 `max_turns` 时框架关闭生成器并记为 truncated。
  被关闭的生成器不能再返回产物，所以可能被截断的产物端口写成可选（`core.number?`）。
  在 `finally` 中释放仿真器：失败、取消与截断都会执行。
- `context.endpoint` 是当前绑定的模型端点：按 `context.endpoint.constraints`（如 `max_frames`）切分控制序列。
- 有状态的模型端点（`stateful=True`）在每个 episode 开始时收到 `reset(session_id)`。
- 续跑：无状态端点逐轮续跑（同样的样本、轮次、输入、参数与绑定不再调用模型），
  有状态端点只复用整条完成的 episode。
- 仿真放进独立环境：声明 `runtime = Runtime(environment=...)` 后，`turns` 在该环境中执行。
- `lanes` 选项按 episode 并发，每个 lane 有自己的工作目录（`context.child`）。
- 规划、搜索、官方 solver 等由 benchmark 拥有整个 episode 的场景覆盖 `rollout(case, model, context) -> ArtifactBundle`：
  `model` 是框架的模型句柄（`Model` 协议：`invoke(inputs, turn=..., parameters=...)`、`reset`、`endpoint`），
  例如 [World-in-World](../../src/worldaakit/benchmarks/world_in_world.py) 把被测模型挂在官方 solver 的世界模型端口上。

## 官方 harness

```python
from worldaakit.harness import HarnessBenchmark
from worldaakit.protocols import ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT

class MySimulation(HarnessBenchmark):
    id = "my-simulation"
    protocols = (ROBOT_ROBODOJO_JOINT, ROBOT_ROBODOJO_EEF)
```

RoboDojo 用 `implementation_for(protocol)` 选择策略执行或 RoboProbe 对话控制器。关节和末端策略共用执行循环，各自指定动作类型。三条路线共用任务、仿真和 `evaluate()`，结果记录实际控制器、执行预算和覆盖率。[RoboDojo 入口](../../src/worldaakit/benchmarks/robodojo.py)

## 自动发现与验证

Registry 递归发现 `benchmarks/` 下模块中定义、声明了自己 `id` 的 adapter 类，跳过 `_` 开头的模块与目录。ID 必须唯一。
仓外包用 entry point 注册，安装后自动发现：

```toml
[project.entry-points."worldaakit.benchmarks"]
physics-understanding = "my_package.benchmark:PhysicsUnderstanding"
```

```bash
worldaakit catalog show --benchmark physics-understanding
worldaakit plan --model openai-chat --benchmark physics-understanding --model-option model=gpt-5
worldaakit run --model cosmos3-edge --benchmark physics-understanding --benchmark-option limit=2
worldaakit catalog docs        # 更新 docs/{en,zh}/catalog.md（内置模型与 benchmark）
```

验收应覆盖正确与错误的绑定、缺失输入、官方评分对照、分组与覆盖率、依赖检查，以及失败或取消后的有效产物恢复；发布结果前请在目标 GPU、真实 API 或完整数据集上做端到端验证。
