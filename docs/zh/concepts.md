# 核心概念

WorldAAKit 用一份具名契约连接被测模型和 benchmark。模型声明能够执行的调用，benchmark 声明评测需要的调用。双方可以独立开发，引用同一份定义。

![WorldAAKit 架构图](../../assets/worldaakit-architecture.png)

| 对象 | 决定什么 | 示例 |
|---|---|---|
| 模型 ID | 被测系统的架构和实现，权重由选项指定 | `pi05` 配合 `checkpoint` |
| Benchmark ID | 数据、任务、环境、流程和评分口径 | `robodojo` |
| 契约（Protocol） | 一次调用的输入、保证的输出和含义 | `robot.robodojo.joint` |
| 本地端点（Endpoint） | adapter 执行一份契约时使用的入口和参数 | Seedance 的 `i2v` 实现 `generation.image_text_to_video` |

## 绑定与兼容性

Planner 比较契约全名和所需标志。前缀用于分组。聊天以有序消息为输入，普通模型返回 assistant message。`image`、`video`、`multi_image`、`interleaved`、`frame_labels`、`multi_turn`、`tools`、`usage` 描述具体能力。相机控制视频生成使用专门的 `generation.camera_to_video`，传递相机控制条件与首帧是该契约的必要条件。

机器人契约固定环境、观测、动作及执行语义。RoboDojo 的 joint 与 eef 分别执行双臂关节与末端目标，工具型 VLM 可经由 `chat` 使用固定的 RoboProbe 脚手架参与，三种路线共用 episode 评分。同样，LIBERO 接受 `robot.libero.osc_pose`（7 维 OSC 动作段）、`robot.libero.osc_pose_joints`（附加手臂关节角）以及多图 `chat`（通过内置测量反馈脚手架驱动），各路线共用统一任务与评分。

`worldaakit catalog matrix` 列出每个 benchmark 的兼容模型与契约。唯一匹配时自动绑定，多份匹配时用 `--protocol` 指定。匹配与权重训练履历无关，`plan` 再单独报告当前配置、数据与环境是否就绪。裁判属于评分实现，生成服务器可单独运行到 `predict`。

## 数据契约

`Case` 保存输入和私有 targets。`Request` 只传本次模型输入、所需输出和生成参数。`ArtifactBundle` 记录按样本对齐的结果和 provenance。普通离线评测直接评分。交互评测由 benchmark 使用绑定的统一模型句柄运行环境，把 episodes 等产物交给自己的 evaluator。

## 执行计划

普通评测编译为三个阶段（`cases → predict → evaluate`），并由阶段身份（Stage Identity）决定跨运行与跨机器的复用：

![WorldAAKit 分阶段执行与缓存复用流程](../../assets/worldaakit-pipeline.png)

- `cases` 校验样本 ID 唯一和端口类型，并把样本引用的文件复制进运行目录。
- `predict` 只拿到 `Case.inputs`。参数按 **用户显式值 > 模型默认值 > `Case.parameters` 建议值** 合并，
  封闭的参数 schema 会过滤模型不支持的建议值，但显式给出的未知或非法参数一律报错。
- `evaluate` 先检查覆盖率，再把 targets 与预测交给 benchmark。

benchmark 实现 `turns()` 或 `rollout()` 时，中间阶段变为 `benchmark.rollout`：episode 在 lane 上运行
（`lanes` 选项按 GPU 固定），无状态端点逐轮续跑，有状态端点整条复用。官方 harness 的
`HarnessBenchmark` 也是一种 `rollout()`，一个任务批一个 episode。裁判在评分阶段按需启动并随阶段关闭。所有形态共享依赖检查、重试、超时、缓存与证据。

## 缓存规则

普通运行默认使用同一实验目录中该模型、Benchmark 和端点的已有结果。任务中断时，已完成样本和已接受任务的回执可用于续跑。用 `--no-cache` 强制重算，需要保留独立对照实验时选择新的 `output_dir`。见[输出与结果复用](results.md)。

## 输出

每次 `run` 新建带时间戳的运行目录（suite 为 `<output_dir>/<name>-<时间>/cells/<model>--<benchmark>/`）：

```text
scorecard.json   result.json   plan.json
artifacts/   cases.jsonl  predictions.jsonl  index.jsonl  objects/   # 内容寻址，保留扩展名
evidence/    provenance.json  events.jsonl  stages/*.json  setup/*.json  cache-index.json
logs/        各进程 stdout/stderr 与进度事件
```

运行目录自包含，可整体移动，复用时自动重定位其中记录的路径。跨运行的持久状态（付费 API 回执、
仿真 episode 检查点）位于 `<output_dir>/.state/`，`plan/setup/doctor` 的记录位于 `<output_dir>/.setup/`。
不同 benchmark 的分数各自解释，框架不计算跨 benchmark 总分。

## 环境与 setup

adapter 用一个 `Runtime` 声明代码在哪个环境运行、那里需要什么（`runtime.py`）：

| 字段 | 用途 |
|---|---|
| `environment`、`environment_file` | 默认 conda 环境名。用户用选项 `environment` 换成环境名、环境目录或解释器路径，`environment_file` 让 setup 创建缺失的 conda 环境 |
| `imports`、`checks` | 在目标解释器里必须可导入的模块与必须通过的 Python 片段 |
| `sources`、`python_paths`、`import_roots` | 固定 commit 的源码（setup 自动拉取并校验）、注入的 PYTHONPATH、模块必须来自的目录 |
| `assets`、`binaries`、`secrets`、`requires` | 必须存在的文件或目录、PATH 上的可执行文件、环境变量，以及用户必须显式接受的条件 |
| `launcher`、`gpus`、`gpus_per_replica`、`shard`、`fail_fast`、`isolate` | 隔离执行的拓扑，`isolate=False` 只准备环境供 `context.call/command` 使用 |

声明中的 `{name}` 引用路径选项，`{source:name}` 引用源码检出目录。框架把它编译成 setup 的需求（core / conda / venv / git）
与隔离执行计划。`requirements_for_run()` 和 `execution` 由此派生，不能覆盖。需求按阶段计算：cases 自己检查数据，
predict 只需要模型的环境，evaluate 只需要 benchmark 的评分环境。`setup` 准备并锁定依赖，`doctor` 只检查，
`run` 只为实际执行的阶段准备环境，缓存命中的阶段不需要环境。worker 入口为 `python -m worldaakit._engine.worker`，
目标环境需要 Python ≥3.10，并能导入本包和 adapter。

`Runtime(isolate=False)` 让 adapter 留在核心进程，官方程序由 `context.command()` 在独立环境执行，无需安装框架，
可使用 Python 3.9。`context.call()` 仍需框架 worker。见[接入方式](adding-a-benchmark.md#官方程序使用独立环境)。

## 进度

在执行方法中调用 `context.report_progress(completed, total, description=..., unit=...)`，每次传累计值，
并行分片用不同的 `source`。外部进程向环境变量 `WORLDAAKIT_PROGRESS_FILE` 指向的文件追加 JSONL：

```json
{"completed": 12, "total": 350, "description": "评分", "unit": "样本"}
```

终端在交互模式原地刷新、重定向时定期输出。未上报总量时只显示运行状态，不伪造百分比。事件记录在
`evidence/progress/<stage>.jsonl`。
