# Suite 与配置

Suite 是一份 YAML，描述模型、Benchmark、输入根目录和输出目录。
它由 `load_suite()` 读取，再展开为若干独立评测组合。命令行选项与 YAML 的完整例子见下文。

## 三类值分别放在哪里

| 配置 | CLI | YAML | 典型内容 |
|---|---|---|---|
| 模型配置 | `--model-option KEY=VALUE` | `model.options` | checkpoint、environment、GPU、API 地址 |
| Benchmark 配置 | `--benchmark-option KEY=VALUE` | `benchmark.options` | data、split、limit、judge、tasks |
| 逐请求参数 | `--parameter KEY=VALUE` | `model.parameters` | seed、steps、fps、temperature |

每个 adapter 接受的选项由 `Option` 声明。未知选项会被拒绝，逐请求参数由 endpoint 的 schema 校验。
用 `worldaakit catalog show --model ID` / `--benchmark ID` 查看实际可配置项，端点的 `parameters` 查看生成参数。

```bash
worldaakit run --model wan2.2-ti2v-5b \
  --benchmark worldmodelbench-i2v \
  --model-option gpus='[0,1]' \
  --benchmark-option limit=8 \
  --parameter seed=42 --parameter frames=121 --parameter fps=24
```

CLI 的 `KEY=VALUE` 使用 YAML 解析：`42` 是整数，`true` 是布尔值，`[0,1]` 是列表，`null` 是空值。
包含 shell 特殊字符或需要明确字符串类型时，在 shell 外层用单引号，内部使用 YAML 字符串引号，
例如 `--model-option 'prefix="answer:"'`。

## 矩阵写法：models × benchmarks

```yaml
name: video-comparison
output_dir: ./outputs/video-comparison
data_root: /data/worldaakit
models_root: /models

models:
  - id: wan2.2-ti2v-5b
    options:
      gpus: [0]
    parameters:
      seed: 42
      frames: 121
      fps: 24
  - id: wan2.2-ti2v-5b-official
    options:
      checkpoint: $WORLDAAKIT_MODELS/Wan-AI/Wan2.2-TI2V-5B
      environment: worldaakit-wan
      gpus: [0]
    parameters:
      seed: 42

benchmarks:
  - id: worldmodelbench-i2v
  - id: phyground
```

`wan2.2-ti2v-5b` 使用默认的主环境 `worldaakit-core`，官方后端与其依赖冲突，改用 `worldaakit-wan`。
两个模型 × 两个 Benchmark 得到四个 cell。suite 顺序执行这些 cell，并发由各 adapter 的模型副本、
异步驱动或仿真 lane 控制。不兼容组合保留在报告中并标为 `not_applicable`，不会强行转换输入输出。

## 显式写法：runs

当不同组合需要不同参数、裁判或路径时，用 `runs`：

```yaml
name: paired-runs
output_dir: ./outputs/paired-runs
runs:
  - model:
      id: wan2.2-ti2v-5b
      options: {gpus: [0]}
      parameters: {seed: 42, frames: 121, fps: 24}
    benchmark:
      id: worldmodelbench-i2v
      options: {limit: 8}
  - model:
      id: mock
    benchmark:
      id: mock
```

每份 suite 选择一种形式：`runs` 或 `models` 与 `benchmarks` 构成的矩阵。配置同时声明两种形式、使用未知字段或重复键都会报错。
推荐把选项放在 `model.options`、`model.parameters` 或 `benchmark.options`。已有 `runs` 的某一侧使用字符串 ID 时仍支持该侧的扁平字段，例如 `model: mock` 搭配 `model_options: {prefix: X}`。将该侧展开为映射后，字段也要移入映射内。

## 顶层字段

| 字段 | 默认 | 含义 |
|---|---|---|
| `name` | YAML 文件名去掉扩展名 | suite 名称与目录名前缀 |
| `output_dir` | YAML 目录下的 `outputs` | 历史结果、缓存搜索和持久状态的根目录 |
| `data_root` | `WORLDAAKIT_DATA` 或 `./worldaakit_data` | `$WORLDAAKIT_DATA` 根目录 |
| `models_root` | `WORLDAAKIT_MODELS` 或 `./worldaakit_models` | `$WORLDAAKIT_MODELS` 根目录 |
| `models`、`benchmarks` | 空 | 矩阵两侧，至少产生一个组合 |
| `runs` | 空 | 显式组合列表 |

`--test` 通过 CLI 启用，加载器不会把 YAML 中的 `test_mode: true` 当作启用开关。
CLI 的 `--data-root` / `--models-root` 覆盖同名 suite 字段，再传入执行进程。

## 路径与变量展开

从项目根目录启动时，默认数据、权重目录分别是 `./worldaakit_data` 和 `./worldaakit_models`。CLI 和数据准备命令读取当前工作目录的 `.env`，CLI 也可用 `worldaakit --env-file /path/to/.env …`。同一变量以已有 shell 环境优先。根目录在 `.env` 中可直接写绝对路径，也可写相对于该文件所在目录的路径：

```dotenv
WORLDAAKIT_DATA=./worldaakit_data
WORLDAAKIT_MODELS=/mnt/shared/checkpoints
```

`.env` 是键值文件。`$(pwd)` 不会执行，`${PWD}` 在存在时引用启动进程的工作目录。要表达“这个 .env 旁边”，直接写 `./`。在 shell 中可用 `worldaakit paths data` 和 `worldaakit paths models` 查看生效的绝对路径，也可用 `export WORLDAAKIT_MODELS="$(worldaakit paths models)"` 将同一路径传给 `hf download`。

根目录优先级为 CLI > suite 显式根目录 > shell > `.env` > 当前工作目录下的默认目录。`$WORLDAAKIT_DATA`、`$WORLDAAKIT_MODELS` 也可作为插件默认路径的前缀，指向本次运行最终选定的根。历史 YAML 中的 `$DATA`、`$MODELS` 继续兼容。指定某项资产时，可直接覆盖该 adapter 的 `data`、`checkpoint` 等选项。

| 写法 | 解释 |
|---|---|
| `output_dir: ./outputs/demo` | 相对 suite 文件目录 |
| `options: {checkpoint: ../weights/model}` | `./`、`../` 开头的嵌套字符串相对 suite 文件目录 |
| `data_root: /mnt/data` | 绝对路径 |
| `checkpoint: $WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge` | adapter 使用路径时按权重根目录解析 |
| `environment: ${MODEL_ENV}` | 加载 suite 时展开环境变量 |
| `environment: ${MODEL_ENV:-abc}` | 变量未设置或为空时使用 `abc` |

嵌套选项中的裸相对路径 `weights/model` 不会自动转成 suite 相对路径，需要该行为时写 `./weights/model`。
`output_dir`、`data_root`、`models_root` 的相对路径始终相对 suite 文件。
未定义的 `${NAME}` 不会自动成为有效位置，运行示例前设置好变量。
`${NAME:-默认值}` 支持普通字符串默认值。

根目录与显式路径的关系：显式 `checkpoint` / `data` 选项优先于 adapter 的默认路径。未显式给出时，
默认的 `$WORLDAAKIT_DATA/...` / `$WORLDAAKIT_MODELS/...` 才从根目录解析。默认路径表见[集成目录](catalog.md)。

每个 suite 在创建 runner 时确定自己的数据根与权重根。一个 Python 进程可运行使用不同根目录的 suite，它们的 worker 使用各自的设置。

## 参数优先级

```text
用户显式 parameters > 模型 endpoint 默认参数 > Case.parameters 的 Benchmark 建议
```

例如 Benchmark 建议 `seed=42`，模型默认 `seed=0`，用户未写 seed 时使用模型默认值 0，
用户写 `parameters: {seed: 109}` 时使用 109。封闭 schema 可以过滤模型不支持的 Benchmark 建议值，
但用户显式提供的未知参数会报错。

生成帧数、分辨率与采样方法影响评测协议和结果，写入配置并在比较时保留。

## 配置裁判与模型权重

裁判由 benchmark 加载。例如 WorldModelBench 默认使用 `vila-ewm-qwen2-1.5b`，可以在该 benchmark 的 `options.judge` 下指定运行环境、GPU 和权重。

```yaml
name: worldmodelbench
models:
  - id: wan2.2-ti2v-5b
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options:
          checkpoint: $WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b
          environment: worldaakit-worldmodelbench
          gpus: [1]
```

多个 benchmark 共用裁判配置时可以引用同一个 YAML 锚点。裁判的权重和评分参数进入评分记录，生成阶段可以在另一台机器独立运行。

同一模型评测两份权重时，分别设置 `model.options.checkpoint` 和 `model.display_name`。只有同时匹配多份契约时才需设置 `model.protocol`，例如 `robot.robodojo.joint`。

## GPU、副本与并发

T1 的 Cosmos 3 Edge 示例通过 `environment: worldaakit-core` 启动独立推理进程。配合 `gpus: [0, 1, 2, 3, 4, 5, 6, 7]` 和 `gpus_per_worker: 1`，每张卡加载一份完整模型，分别处理不同样本。单卡运行时设置 `gpus: [0]`。该模型的 `chat` 端点省略 `environment` 时，Transformers 在主进程中使用 `device_map="auto"`，此时可在启动前用 `CUDA_VISIBLE_DEVICES` 限制可见设备。

| 选项 | 放置位置 | 作用 |
|---|---|---|
| `gpus: [0, 1, 2, 3]` | 模型或裁判的 `options` | 明确可用 GPU 编号 |
| `gpus_per_worker: 2` | 模型或裁判的 `options` | 通用隔离模型每副本使用 2 卡，四卡形成两个副本 |
| `concurrency` | 异步模型或支持它的裁判选项 | 在途请求数，具体解释和默认值由 adapter 决定 |
| `gpus`、`per_gpu` 或 `lanes` | 交互 Benchmark 的 `options` | 按 episode 分配仿真 lane |
| `max_new_tasks` | 异步模型的 `options` | 新任务预算，0 表示只恢复已知任务 |

并行方式取决于 adapter：FSDP、Ulysses、张量并行或原生服务均由模型声明。各集成支持的多卡选项见对应专题与 `catalog show`。

## 选项与缓存作用域

每个选项都会声明所属作用域（scope），决定它计入哪些阶段的身份指纹（在 `--score-from DIR` 严格归档复用与 `worldaakit serve` 握手校验时核对）：

| scope | 典型值 | 影响的阶段身份 |
|---|---|---|
| 模型 `predict` | 权重、输出相关设置 | `predict`（及下游 `evaluate` 身份） |
| Benchmark `cases` | 数据、split、limit | `cases`（及全部下游阶段） |
| Benchmark `evaluate` | 评分设置 | 仅 `evaluate` |
| `runtime` | GPU、环境、并发、服务地址 | 不计入阶段身份 |

普通运行将 `output_dir` 视为一次实验边界，默认会复用同一 `output_dir` 下已完成的阶段和按样本保存的预测结果。若更改了权重、生成参数或评分配置并需要重新计算，请使用新的 `output_dir` 或显式传入 `--no-cache`（对归档预测重新评分可使用 `--score-from DIR --no-cache`）。同样的默认值，省略选项与显式写出在严格归档核对时也可能形成不同身份，使用 `--score-from` 时请保持配置写法一致。详见[缓存与结果](results.md)。
