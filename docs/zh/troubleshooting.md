# 常见问题与排错

从失败的阶段开始定位：查看终端的 `run_dir`、`scorecard.json` 的 `stages`、对应 `logs/` 与
`evidence/stages/`。suite 先检查 `run.json`，找到失败 cell。重复运行前保留输出目录，便于恢复和比较。

## 找不到命令或包

**`worldaakit: command not found` / `No module named worldaakit`。** 确认激活的 Python 环境，在
`WorldAAKit/` 执行 `python -m pip install -e .`，用 `python -m worldaakit --help` 确认解释器入口。

**主环境可用，worker 报缺包。** 标准 Hugging Face 模型默认在主环境运行，缺 Torch 等依赖时在主环境安装 `hf` extra。
其他模型、裁判或仿真器的目标环境也需安装本包。检查 `options.environment` 是否指向正确环境，
再用该环境的 Python 安装对应依赖和本项目。VILA、Wan 官方栈与主环境的冲突见[环境说明](environments.md)。

## 参数错误

**`unrecognized arguments: --test`。** `--test` 只用于 `worldaakit suite ...`。
单个组合用 `--benchmark-option limit=8`，仿真和分组任务按专题选择子集。

**`unrecognized arguments: --env-file`。** 将它移到子命令之前：
`worldaakit --env-file PATH run ...`。

**未知 option / parameter。** 查看 `catalog show`：checkpoint、GPU、环境是模型 options，
数据、limit、judge 是 Benchmark options，seed、steps 等生成参数写 `parameters`。
参数是否支持由当前 endpoint 决定，不同模型不一定接受相同参数名。

**字符串变成字典或布尔值。** `KEY=VALUE` 用 YAML 解析。例如带冒号的字符串需要明确引号：
`--model-option 'prefix="answer:"'`。在 suite 中也用 YAML 字符串引号保留想要的类型。

## 路径和数据

**提示设置 `WORLDAAKIT_DATA` / `WORLDAAKIT_MODELS`。** 配置根目录，或显式提供对应 data/checkpoint
选项。缺失提示中的 `$WORLDAAKIT_DATA/...` / `$WORLDAAKIT_MODELS/...` 是期望逻辑位置。

**同一配置换目录执行后读错文件。** suite 嵌套字符串只有以 `./`、`../` 开头时才相对 YAML 文件解析，
CLI 相对路径按启动时工作目录。检查是否遗漏 `./`，或改用逻辑根目录与绝对路径。

**自定义变量没有展开。** 请核对 YAML 使用的名称，并在启动 CLI 的 shell 或 `.env` 中设置。内置资产根目录使用 `WORLDAAKIT_DATA` 和 `WORLDAAKIT_MODELS`。

**只跑 8 条仍提示需要完整清单。** 一些 Benchmark 先校验完整官方数据再选择子集。
保留 WorldModelBench 350 条、PhyGround 250 条等完整清单，不要手工裁文件来实现 `--test`。

**PhysBench 缺少配置或答案文件。** 公开 Hugging Face `test.json` 不含答案，需通过 `python -m worldaakit.benchmarks._backends.physbench.data`（依次执行 `download` / `prepare` / `validate`）关联官方公开答案并生成 manifests。详见 [PhysBench 手册](benchmarks/physbench.md)。

## 不兼容或未就绪

**`not_applicable`。** 根据原因检查 protocol、端口、模态、状态和动作语义。
多个 endpoint 时指定名称。机器人动作相同维度也可能是不同空间，查看 frame、rotation、gripper、chunk 等约定。

**`blocked`。** 查看是否缺少必要裁判配置、官方协议或必须显式接受的条件。

**`needs_setup` / doctor 失败。** 从报告中查具体缺失项：模块导入、源码 commit、二进制、权重分片、数据文件或环境变量，补齐后重新运行 `setup` / `doctor`。

## GPU 与仿真启动

**显存不足。** 查看实际模型/裁判占用和副本拓扑，减少并发或副本、使用该模型支持的多卡方式或 offload。
改变分辨率、帧数等会改变结果配置，比较时记录新的设置。

**ImportError / CUDA 算子不可用。** 在报错进程所属环境检查 Torch、CUDA、FlashAttention、Torchvision/MMCV
等组合，具体要求在[环境说明](environments.md)及[生成专题](generation.md)。

**仿真器黑屏、EGL/Isaac 初始化失败。** 先在目标服务器确认该 Benchmark 的仿真与渲染环境，
查看仿真进程日志和导入审计。RoboTwin、RoboDojo、LIBERO 使用的运行栈不同，按对应专题诊断。

**机器人评测结束时提示 `Abnormal episodes counted as failure`。** 有回合在允许的尝试次数内始终没有交出结果
（挂起、崩溃、超时或模型 API 放弃），已计为失败并计入分母。`<run_dir>/abnormal-episodes.json` 与结果 metadata
的 `abnormal_episodes` 列出任务、回合与种类。出现 `REMINDER` 说明占比超过 `abnormal_warn_ratio`，先检查仿真环境
与模型服务再采用分数。详见[异常回合计为失败](robotics.md#异常回合计为失败)。

**`LaneFault: … consecutive abnormal episodes … that no earlier run confirms`。** 同一条 lane 上连续多个回合异常，
且没有更早的运行确认过它们，框架判断问题在 lane（GPU、模型服务、API 网关）而不在回合，一个都没有计入。
检查后重新运行，仍然失败的回合才计为失败（`api_failure` 除外，它每次都会停下 lane）。

**`ResourcePressure: the lane's GPU had no memory for the unit`。** 失败输出里有 `cannot create buffer` 或
`out of memory`：显存被同卡的其他进程占用。这类失败不重试、不计数，等显存空出后重新运行同一配置即可续跑。

## 缓存和分阶段评分

**重复运行却未命中缓存。** 检查输出根目录、模型、Benchmark、端点和实际样本，以及历史产物是否完整。上次预测中断时，整阶段会显示未命中，随后会恢复已有的逐条结果。

**`--score-from` 缺少匹配阶段。** 确认复制了完整运行目录与 evidence，不要只复制视频。
生成/评分两边使用相同的模型配置、参数、端口与样本。若评分器升级导致 cases 重建，需要原始数据。
评分阶段不会自动补生成，完整规则见[分阶段运行](phased-evaluation.md)。

**改代码后仍复用旧结果。** 默认读取原实验已有结果。要按新实现重算，指定新的输出目录或传 `--no-cache`。

## API 与服务

**模型名称/契约/选项不一致。** `worldaakit serve` 两端需要同一份 adapter 契约和影响结果的选项，
非默认 checkpoint 两端都写。GPU、环境等运行期选项可不同。

**连错 API。** `endpoint_url` 连接 WorldAAKit 服务，`openai-chat.base_url` 连接原生 OpenAI 兼容接口。
Seedance 等原生供应商地址由各自 adapter 选项定义。

**HTTP 或认证失败。** 对外监听 `worldaakit serve` 必须指定 token 环境变量，客户端的 `api_key_env`
指向对应变量。非回环明文 HTTP 需要显式 `allow_http: true`，通常使用隧道或 HTTPS 反向代理。

**API 已提交但中断。** 重跑同一配置以恢复回执。需要只恢复已接受任务时，将支持的模型选项
`max_new_tasks` 设为 0。提交结果不明时不自动重提，Seedance 的策略详见
[并发与续跑](models/seedance25.md#并发限速与续跑)。

## 有得分但缺少总分

检查覆盖率和该 Benchmark 的聚合条件。VBench2 完整总分
要求全部维度有效，Physics-IQ 视频不足 5 秒会失败。不是所有“处理完成”的条目都可进入评分。
具体分母与单位见[生成专题](generation.md)或[机器人协议](robotics.md)。
