# 机器人与具身评测

机器人 benchmark 保留官方仿真 harness：任务批处理、reset、成功判定与聚合都来自固定版本的上游代码，
框架负责任务阶段、模型会话、超时、重试、缓存、续跑和导入审计。

## 策略与 harness 怎样相连

策略与 benchmark 共享一份以环境命名的契约。模型 adapter 把原生动作转成环境命令，benchmark 负责采集观测、执行动作和评分。每次任务尝试前，模型按契约重置。原生仿真进程可通过 `Model.serve()` 和本机通道调用独立环境中的策略。

| Benchmark | 契约 | 模型或执行方式 |
|---|---|---|
| `libero` | `robot.libero.osc_pose`、`robot.libero.osc_pose_joints`、`chat` | OSC 动作策略（π0.5、OpenWAM、VPP2、InternW0-Δ、Cosmos 3）或多图 `chat` VLM（通过内置测量反馈脚手架驱动） |
| `robodojo` | `robot.robodojo.joint`、`robot.robodojo.eef`、`chat` | π0.5、OpenWAM 或带工具的多模态模型，按同一任务成功率评分 |
| `robotwin2` | `robot.robotwin.joint`、`robot.robotwin.eef` | π0.5 输出 14 维关节命令，OpenWAM 输出 16 维双臂末端命令 |
| `vidman-calvin` | `robot.calvin.rel_eef` | CALVIN 的相对末端动作 |

harness 的入口在 `benchmarks/`（`libero.py`、`robotwin2.py`、`robodojo.py`），客户端、任务清单与补丁在 `benchmarks/_backends/<name>/`。策略入口在 `models/`
（`pi05.py`、`openwam.py`、`cosmos3_policy.py`……），推理与服务端在 `models/_backends/<name>/`。两侧互不
引用。`worldaakit new model|benchmark <id> --harness` 生成一对引用同一具名契约的骨架。

## 运行

首次运行可按下方[最小运行样例](#最小运行样例)准备数据和权重。
完整配置模板在 [LIBERO](../../examples/libero/)、[RoboTwin 2.0](../../examples/robotwin2/) 和 [RoboDojo](../../examples/robodojo/)。填写 checkpoint、资产和运行环境后：

```bash
worldaakit suite plan   --config my-libero.yaml
worldaakit suite setup  --config my-libero.yaml      # 拉取固定源码与补丁，检查环境，写锁
worldaakit suite doctor --config my-libero.yaml
worldaakit suite run    --config my-libero.yaml
```

首次接入在自己的配置副本中限定 `tasks`（如 `[libero_spatial/0]`）并设 `episodes: 1`，它只验证端到端链路，
结果标为 diagnostic。任务 ID 为 `<suite>/<从 0 开始的序号>`。

- 固定源码由使用它的插件在 `Runtime.sources` 里声明（url、完整 commit、子模块、补丁，补丁随插件放在
  `_backends/<name>/patches/`，汇总见[内置模型与 benchmark](catalog.md#setup-自动拉取的固定源)）。两侧需要同一仓库时
  各自声明，补丁不同就是两个检出。setup 拉取并校验，每次运行从缓存创建自己的源码视图。补丁包括逐回合记录、
  异常清理、服务身份核验与兼容性修正。影响物理行为的改动提升 benchmark 版本，历史结果保留原版本。
  观测、动作、成功判定和评分遵循对应协议。本地镜像可用
  `WORLDAAKIT_SOURCE_MIRRORS` 加速，内容仍以 commit 为准。源码缓存默认 `~/.cache/worldaakit`。
- 运行环境用选项 `environment: /envs/x/bin/python` 引用已有解释器（或环境目录、conda 环境名）。
  给出 `environment_file` 时 setup 会创建缺失的 conda 环境。`run` 不安装依赖。各仿真与策略环境的安装步骤见各自[Benchmark 手册](benchmarks/README.md)。
- RoboTwin 2.0 可用 `curobo_overlay` 指向与当前 PyTorch/CUDA、GPU 架构匹配的独立
  cuRobo 构建目录，目录中须有 `curobo/` 和 `build-manifest.json`。setup 检查导入来源，原环境无需覆盖。
- 数据与权重默认在 `$WORLDAAKIT_DATA`、`$WORLDAAKIT_MODELS` 下（LIBERO 资产为 `$WORLDAAKIT_DATA/libero-unified`），也可显式配置。
- 每个任务是一个 episode，在 lane 上执行：benchmark 选项 `gpus` 与 `per_gpu` 展开为按 GPU 固定的 lane
  （或直接写 `lanes: [{gpu: 0}, {gpu: 1}]`）。Cosmos3 系列的官方客户端不支持并行槽位。
- 官方 harness 的运行期选项 `start_stagger_seconds`（默认 0）让同一进程的各 lane 依次启动原生任务，两次启动
  至少间隔这么多秒，等待不计入任务时限。多个 lane 同时放行（例如共用一次模型加载）时，同一秒初始化的仿真
  可能整节点一起崩溃。
- RoboDojo 的运行期选项 `simulator_gpu_pool`（如 `"0,1,2,3"`）：某张 GPU 上的仿真报出 Vulkan
  `ERROR_DEVICE_LOST` 后，本进程中原定在这张卡上的后续任务改到池中负载最低的健康 GPU 启动仿真，attempt 目录
  写 `simulator_gpu.json`。只改放置，不改任务、回合、种子与计分，池中没有健康 GPU 时留在原卡。
  隔离的 Isaac 配置（`isaac_isolation_root`）关闭崩溃上报，崩溃后不再花 15 分钟以上写转储。
- RoboDojo 的 lane 放置：每个 lane 的 `gpu` 在 `colocate_policy_simulator: true` 时同时是策略与仿真的 GPU，
  设置运行期选项 `simulator_gpu_offset: n` 时策略在该卡、仿真在其后第 n 张卡，两者都不设时各 lane 沿用显式的
  `policy_gpu` 与 `simulator_gpu`。模型 GPU 由 lane 的 `model.gpus` 给出（两卡策略写 `"0,1"`）。只改放置。

## LIBERO 评测口径

`libero`（别名 `libero-unified`）使用统一的物理栈与评测口径，实际运行参数记录在每个结果的 `metadata.evaluation_profile` 中：

| 路线 | 默认 seed | 默认静置步数 | 默认重规划 | 默认步数上限 | 可配选项 |
|---|---|---|---|---|---|
| `libero`（`robot.libero.osc_pose`、`robot.libero.osc_pose_joints`） | 0 | 5（全零动作，另计） | 5 | 600 | `seed`、`wait_steps`、`max_steps`、`replan_steps`、`episodes`、`tasks` |
| `libero`（`chat`，内置测量反馈脚手架） | 0 | 5（全零动作，另计） | — | 600 | `seed`、`wait_steps`、`max_steps`、`episodes`、`tasks`、`feedback_protocol`、`memory`、`max_calls`、`max_tokens`、`reasoning_effort`、`image_history_turns` |

每任务使用官方初始状态的前 50 项，完整协议为四个 suite 各 10 个任务、共 2,000 回合（LIBERO-10 子集使用 `tasks: ["libero_10/0", ..., "libero_10/9"]`）。先按任务算成功率，再在 suite 内等权平均，四个 suite 都在时才报告四 suite 平均，同时报告任务覆盖率与回合覆盖率。`protocol_complete` 要求完整覆盖且遵循默认口径，`configured_complete` 标记自定义超参数运行是否跑完所选任务与回合。

各路线的要点：

- **OSC 动作策略（`robot.libero.osc_pose` / `robot.libero.osc_pose_joints`）**：benchmark 提供正立 256 像素双相机帧、末端位置与四元数（xyzw）、两指关节位置和指令（`osc_pose_joints` 额外提供 7 维手臂关节角）。图像缩放与动作表示转换由模型侧完成（π0.5 负责 pad-resize 与四元数转轴角，OpenWAM 和 Cosmos 3 在模型侧将原生 rot6d 转换为 7 维 OSC）。`cosmos3-nano-policy` 的 `binding` 可在模型环境中用 CPU 生成：`python -m worldaakit.models._backends.cosmos3_policy.libero.prepare --framework <cosmos-framework> --checkpoint <Hub 快照> --vae <Wan2.2 VAE> --attention-root <flash-attn-3> --output <新目录>`。
- **Chat 测量反馈路线（`chat`）**：内置在 `libero` 中，供任意支持多图交错的 `chat` 模型（如 `hf-chat`、`openai-chat`）直接参评。benchmark 负责测量反馈提示词、`{program, memory}` AST 编译（`A1` 或严格 `A`）、回合内记忆、调用预算和非学习 OSC 位姿伺服。结果同时记录模型身份与脚手架配置。

外部 OpenAI 兼容服务应在评测前完成一次真实图文生成，`/v1/models` 返回成功不代表延迟编译的 GPU 内核可用。
启动服务时把模型环境的 `bin` 加入 `PATH`，并记录服务版本、启动参数和环境变量。
vLLM 0.31.0 的可选 FlashInfer all-reduce 需要可用的编译工具链，若编译器与 CUDA 头文件不匹配，
可在服务进程中设置 `VLLM_ALLREDUCE_USE_FLASHINFER=0`，再验证图文生成及任务执行。
该设置属于模型服务的运行配置，不由 benchmark 修改；请随结果一并记录服务端配置差异。

### 统一 LIBERO

[统一入口配置](../../examples/libero/libero_unified.yaml)在一个 suite 里依次评测榜单的七个策略，
每个策略的设置与各自的 `<模型>_libero_unified.yaml` 相同（40 个任务 × 50 回合）。三个入口共享环境循环，分别声明轴角 chunk（5 步重规划）、列 6D chunk
（16 步重规划）和单步列 6D 动作（1 步重规划）。模型名称不参与 benchmark 内的分派。
动作转换分别保留原生轴角命令、连续的 0–1 夹爪映射、开度取反及原生裁剪，预处理仍由模型完成。

仿真固定 LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`、Python 3.10、robosuite 1.4.0、
MuJoCo 2.3.7、NumPy 1.22.4、Torch 2.5.1 和 SciPy 1.10.1，启动时检查版本。每回合重建环境，
先执行 5 次全零静置动作，再执行至多 600 次策略动作。环境随机数独立于策略，只使用原生成功判定。

四项运行资产 `assets_manifest`、`runtime_freeze`、`egl_manifest`、`libero_config` 在 CPU 上生成。
先把 GLVND 用户态库放进独立目录（Ubuntu 的 libegl1、libglvnd0、libopengl0，不含 NVIDIA 驱动库），再运行生成器：

```bash
mkdir -p /runtime-assets/egl/lib && cd /runtime-assets/egl/lib
cp -P /usr/lib/x86_64-linux-gnu/lib{EGL.so.1,GLdispatch.so.0,OpenGL.so.0}* .
ln -s libEGL.so.1 libEGL.so && ln -s libGLdispatch.so.0 libGLdispatch.so && ln -s libOpenGL.so.0 libOpenGL.so
cd -
python -m worldaakit.benchmarks._backends.libero.prepare_unified --libero-root /datasets/LIBERO \
  --environment /envs/libero-unified/bin/python --egl-dir /runtime-assets/egl/lib --out /runtime-assets/libero-unified
```

生成器先在仿真环境里执行 benchmark 自己的运行时检查，再在新目录写出 `libero-assets.json`、
`simulator-freeze.json`、`egl-manifest.json` 和 `libero-config/config.yaml`，并打印四个选项的取值。
文件不含时间戳，相同输入得到逐字节相同的文件，结果身份不变，benchmark 用同一份代码校验它们。
资产清单是 `libero_root/libero/libero/assets` 下逐文件的 SHA-256 及其 `stable_hash`，首次任务校验整个资产树。
包清单列出仿真环境不含用户 site-packages 时可见的全部发行包。EGL 清单记录目录中每个库及其哈希。
模型须提供已核验的内容身份：π0.5 和 OpenWAM 的 checkpoint 需有完整下载校验记录，Cosmos3 使用已核验的 binding。

每个回合在独立且受导入审计的子进程里运行，正常退出后才封存原生结果、trace 和来源证据。
续跑仅复用连续的已核验前缀，并经公开的 `sampling_state` 接口恢复策略 RNG。π0.5 使用原生 JAX key，
按查询固定 seed 的策略保留各自语义。异常继续报错，不转换为模型零分，也不自动重试。
结果分别记录环境比较键、动作接口与完整 profile。

### 自训练 Cosmos3 Edge / Super

`cosmos3-edge-policy` 与 `cosmos3-super-policy`（对应 release binding `cosmos3-edge-selftrained-liberoall-iter5000-ema`、`cosmos3-super-selftrained-liberoall-iter5000-ema`）使用各自在 LIBERO-all 上监督微调至 `iter_000005000` 的 `net_ema` 权重。
这两份权重尚未发布到 Hub，运行需要原训练产物及其已核验的 binding，
不能用基础权重或社区 checkpoint 替代。模型只消费观测、生成动作，评测时限与成功判定由所选 benchmark 决定。

binding 除 Cosmos3 通用资产外，还需包含训练退出记录、checkpoint receipt（iteration 5000、weights `net_ema`）、
tokenizer 等辅助资产清单，以及固定 `f44bc4775e748a7c61abc1c4a919c9449d1e5985` 的 framework 源码清单。
启动会校验文件、哈希、训练退出码和模型配置，`framework_source` 必须与 binding 指向同一个检出。
Edge 使用单进程加载并逐张量核对 EMA。Super 的 binding 必须记录已核验的 `buffered-parallel-ema-read-v1`
加载器和双进程布局（DP shard 2、CP 2、DP replicate 1、CFG 1），不得改动采样与 seed。

Super 由框架的 `torchrun` 模型会话启动两个进程，各进程都执行同一条端口请求。加载器返回完整的 EMA 值核对记录，
每个进程保存原始记录，汇总记录参与模型身份。加载耗时单独保留，不影响续跑身份。

自训练 Edge 与 Super 的统一 `libero` 完整配置见 [cosmos3_edge_selftrained_libero_unified.yaml](../../examples/libero/cosmos3_edge_selftrained_libero_unified.yaml) 与 [cosmos3_super_selftrained_libero_unified.yaml](../../examples/libero/cosmos3_super_selftrained_libero_unified.yaml)（`replan_steps: 16`）。

## RoboTwin 与 RoboDojo

| benchmark | 完整范围 | 聚合 |
|---|---|---|
| `robotwin2` | 封存的 expert-feasible 清单，每个设置 50 × 100 episodes | 先按任务算 SR，再等权平均 |
| `robodojo` | 42 个逻辑任务、54 个执行项、2,100 episodes | 五个维度分别聚合，再等权平均。score 为百分数，SR 为 0–1 |

- RoboTwin 2.0 运行 OpenWAM 的 RoboTwin 客户端（封存清单、逐步 RNG 域、按任务的步数上限），适配层把观测经通道交给
  模型，末端答案转成 RoboTwin 的 16 维命令（6D 旋转转 xyzw 四元数）。prompt 模板与状态拼接归模型（OpenWAM 用训练时的
  模板与 EEF20，pi0.5 用原始指令与关节向量）。每个 episode 开始时模型被 reset，`policy_rng` 可恢复的策略（pi0.5 的
  `torch_rng_v1`）采样流跨 episode 延续，与每任务一个策略服务相同，续跑与重试经 `sampling_state` 恢复。
- RoboTwin 的 `task_config` 只能为 `demo_clean` 或 `demo_randomized`。
- RoboDojo 需要 Isaac Sim 5.1，接受 EULA 后显式设置 `accept_isaac_eula: true`。两个 profile 共用任务、仿真、恢复与评分：
  - `robodojo`：仿真进程运行 RoboDojo 的评测客户端和本 benchmark 安装的 XPolicyLab deploy 循环（与 OpenWAM、Pi_05
    官方循环逐行相同）。XPolicyLab 的 websocket 客户端换成通道客户端，每次 `get_action_batch` 是一次统一调用。模型在自己的
    会话里运行策略包的 `Model`（只收到自己的 deploy 键和 `arx_x5` 本体，不收到 RoboDojo 的任务键）。端点约束 `batch`
    决定逐环境还是批量，`policy_rng` 可恢复时采样流跨环境 reset 延续。
  - `robodojo-roboprobe`：固定版本的 RoboProbe EEF scaffold（智能体、工具与规划器，经清单逐字节核对）在仿真进程运行，
    一个原生环境、关节轨道、每次采样前渲染两次（RoboDojo e363e26）。它的每次补全是对 lane 模型的一次 `CHAT` 调用，结果同时
    记录模型身份与 scaffold 身份。可见reasoning字段仅作记录，不作为额外通过门槛，不补造回复缺失的字段，唯一例外：既无 `content` 也无工具调用（只有推理）的回复，会作为空的 assistant 消息交给 scaffold，由它的有限修复处理，响应记录保留原始回复并标注 `empty_reply_normalized`。工具解析与成败仍由原生scaffold决定，原生任务一发布 `success` 回合即结束。模型侧的 provider 设置（如 `extra_body` 中的 `chat_template_kwargs`、`request_profile`、`max_retries: 0`）是模型选项。
  两个 profile 的 `rigidhierarchy1` 版本在 `RigidObject` 创建外层刚体前，移除其子节点重复的
  `RigidBodyAPI` 和 `PhysxRigidBodyAPI`，让子碰撞体归属外层刚体。修正仅作用于单刚体对象加载器，
  保留原始资产文件、碰撞几何、变换和已写入属性，articulation 加载器保持原实现。
  比较不同物理层级时，分别指定输出目录，确保每组成绩来自对应的仿真设置。
  设置
  `isaac_isolation_root` 为每个 worker 提供独立的 Kit 设置、日志与编译缓存。可选运行资产
  `isaac_extension_cache` 指向已下载的扩展目录，通过 Kit 的 `--ext-folder` 供隔离仿真使用。
  目录须保留扩展原版本（固定 IsaacLab 要求 URDF importer 2.4.31），路径不能含空白。
  若 GPU 无法访问 USD 引用的远端材质，可设置 `isaac_asset_mirror` 为 JSON 清单：
  `{"files": {"relative/file.mdl": {"url": "https://original/asset.mdl", "sha256": "..."}}}`。
  文件相对清单所在目录保存，须包含材质引用的贴图。启动时核验字节哈希，通过
  [Omniverse URL aliases](https://docs.omniverse.nvidia.com/kit/docs/client_library/latest/docs/python.html#omni.client.set_alias)
  读取原始资产副本，不改 USD 文件或材质内容。
  `vulkan_compat`（见 `scripts/isaac51-rtx-compat/`）只影响仿真进程。
  设置 `start_episode` 后每个执行项是一轮：运行该任务原生布局 `[start_episode, start_episode + episodes)`，
  布局编号、布局文件、顺序与评测 seed 同整任务。超出任务原生回合数（25/50）的部分截去，没有剩余布局的任务不属于该轮。
  例如每轮 `episodes: 10`，起点 0/10/20/…，第一轮也显式写 `start_episode: 0`。不设该选项时任务定义、结果身份与缓存不变。
  每次原生运行前写入该运行的 resume 清单（尚无回合，范围外布局列为 abandoned），原生 `SeedManager` 据此只排队范围内的布局，
  不改原生源码。整任务用后续备用布局顶替原生剔除的布局（不稳定、无效或 PhysX 放弃），一轮不取范围外布局：
  被剔除的布局没有结果，评测把它们记入 `native_excluded_layouts` 并打印一行。结果只接受范围内互不重复的布局。
  异常回合按范围内缺少结果的布局逐个记为带标记的失败（`episode_id` 为 `<任务>/layout-<n>`）。
  一轮不支持 `batch_cache_dir` 与 `cuda700_failure_policy: score`。合并各轮时按（任务, `layout_id`）拼接各轮的
  `native/episode_results.jsonl` 再按维度聚合，同一布局出现两次会被拒绝。

RoboProbe 的聊天服务还须支持 `tools` 与 `tool_choice: auto`，`/v1/models` 可用或纯文本补全成功不足以验证这一点。
RoboProbe 的 `imitate_sorting_sequence` 会将观察到的示范帧加入首次规划请求，实际请求可包含 75 张图像。
服务容量须同时覆盖示范帧、当前视图和保留的历史图像，例如设置 vLLM
`--limit-mm-per-prompt '{"image":128,"video":0}'` 后，用完整的实际请求验证容量，
不删减示范帧或按模型名改变 benchmark 输入。
启动模型服务时按实际权重选择工具解析器。例如 [Qwen3.5 官方部署说明](https://huggingface.co/Qwen/Qwen3.5-27B#vllm)
要求 vLLM 添加 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`，并使用 `--reasoning-parser qwen3`。
运行仿真前，用带图像和工具定义的独立请求确认返回结构化 `tool_calls`，就绪探针不计入评测。
探针须覆盖实际请求的采样方式：仅 `temperature: 0` 成功不能验证随机采样内核。记录模型服务使用的
采样后端，调整后端时保留原请求参数，不宣称不同实现的输出逐位一致。
上下文容量须容纳多轮历史、图像 token 与原始输出预算之和，短请求成功不能验证长对话。
若部署上限低于权重原生支持的范围，应调整服务容量并重放失败请求，不截断 benchmark 历史或缩减输出预算。
这些是模型服务的部署设置，不放进 benchmark 选项，也不按模型名改变任务或工具协议。

### Cosmos 3 动作策略

`cosmos3-edge-policy`、`cosmos3-nano-policy`、`cosmos3-super-policy` 各是一个架构，在标准 `robodojo`（关节轨道）
和 `robotwin2` 上实现 `robot.robodojo.joint` 与 `robot.robotwin.joint`，按绑定的契约选择 backend：

| 模型 | RoboDojo | RoboTwin |
|---|---|---|
| Edge | FluxVLA，确定性算法开启，`torch_rng_v1` | cosmos-framework 单卡，domain 11，`numpy_pcg64_v1` |
| Nano | FluxVLA（发布的 FluxVLAEngine 运行目录或自训 binding），`torch_rng_v1` | FluxVLA，embodiment 21，`torch_rng_v1` |
| Super | cosmos-framework 两卡 FSDP，domain 31，`numpy_pcg64_v1` | cosmos-framework 两卡 FSDP，domain 21，`numpy_pcg64_v1` |

RoboDojo 每次调用为每个运行中的环境返回一段 32 步绝对关节动作（XPolicyLab 的 joint 布局，不裁剪、不翻转夹爪）。
RoboTwin 每次调用执行 32 步动作段中的一步，指令变化或 episode reset 时丢弃剩余步，采样流跨 episode 延续。
权重、配置与统计都是选项：FluxVLA 用 `checkpoint`、`binding`、`statistics`，cosmos-framework 用
`checkpoint`（分布式检查点目录）、`binding`（`native-config.yaml` 与 `normalization.json`）、`tokenizer`，
可选 `checksums` 逐分片核对两卡加载的 BF16 权重。源码由 `setup` 按固定版本获取：FluxVLA `cd9206a` 加一个补丁
（三个注册表只在依赖存在时导入需要 FlashAttention 或自编译内核的可选策略），cosmos-framework `f44bc47` 不改动。
`flux_source`、`framework_source` 可改指本地源码树。

#### RoboDojo 与 RoboTwin 上的 binding 内容

`binding` 是一个目录，里面的文件来自产出 checkpoint 的那次训练；本仓库只读取它们。（LIBERO 的 binding 是准备好的 `binding.json`，见[自训练 Cosmos3 Edge / Super](#自训练-cosmos3-edge-super)。）

| 模型与 benchmark | 后端 | `checkpoint` | `binding` | 其他选项 |
|---|---|---|---|---|
| Edge、Nano 在 RoboDojo | FluxVLA | state-dict 文件（`model.pt` 或 `.safetensors`），严格加载，所有张量都取自它 | 发布的 FluxVLA 运行目录，或含 `model-config.json` 与 `eval-config.json` 的目录 | `statistics`：`dataset_statistics.json`，默认取运行目录里的，否则取 checkpoint 旁边的 |
| Nano 在 RoboTwin | FluxVLA | FluxVLA 训练 checkpoint（`training.pt`），只读其中的 `model` 条目 | `model-config.json`、`dataset-config.json`、`normalization.json` | 无 |
| Edge 在 RoboTwin；Super 在 RoboTwin 与 RoboDojo | cosmos-framework | 分布式检查点目录 | `native-config.yaml`、`normalization.json` | `tokenizer`（必填）、`checksums`（可选）、`domain_id` |

- **发布的 FluxVLA 运行目录。** 不需要别的文件：框架读取其中的 `config.json`（`inference_model` 与 `eval` 两节，须描述 32 步、14 维的发布版本）和 `tokenizer/`。[cosmos3_nano_robodojo_fluxvla.yaml](../../examples/robodojo/cosmos3_nano_robodojo_fluxvla.yaml) 用的公开 `limxdynamics/FluxVLAEngine` Nano 运行目录就是一例。
- **`model-config.json` 与 `eval-config.json`。** 训练运行 `config.json` 里的推理模型配置，以及 `eval` 节（`dataset.transforms` 与 `denormalize_action`）。模型配置里的预训练路径会被忽略，所以不需要基座模型。这里不会改写 tokenizer 变换，其 `model_path` 必须已经指向你的 tokenizer 目录。
- **`dataset-config.json`。** RoboTwin 训练数据集配置。只读其中的 `ProcessCosmos3Prompt` 与 `NormalizeStatesAndActions` 两个变换，caption dropout 强制为 0。
- **`normalization.json`。** RoboTwin 用键 `robotwin_all`，存关节状态与动作的统计量；RoboDojo 在 cosmos-framework 上用键 `robodojo_arx_x5`，其中 `action` 是分位数统计量。
- **`native-config.yaml`。** checkpoint 训练所用的 cosmos-framework 配置，作为推理配置使用。加载时不会换入 EMA 权重，所以要把想评估的权重导出到 checkpoint 里。
- **`tokenizer`。** 模型训练所用的 tokenizer 目录。
- **`checksums`。** 可选，对两卡 BF16 加载做完整性核对，JSON 形如 `{"checksums": {"net.<参数名>": {"rank_chunks": [[a, b], ...], "full": [a, b]}}}`。对每个分片，`a` 是 16 位比特模式之和，`b` 是按位置加权之和（对 2^61 − 1 取模，位置对 1,000,003 取模后加 1）；见 `_backends/cosmos3_policy/world2.py` 里的 `verify_weights`。不一致会终止加载。

## 证据与续跑

每个任务一个阶段，attempt 目录 `tasks/<task>/<attempt>/` 保存 `manifest.json`、`service.json`、
`policy_imports.json`、`simulator_imports.json`（策略与仿真实际导入的模块来源）。规范化结果在
`native/episode_results.jsonl`、`native/summary.json`，原始结果是内容寻址产物。缺失或重复 episode、
错误 split、汇总与明细不一致都会让任务失败。

RoboDojo 未启用 `batch_cache_dir` 时，仿真命令正常返回后还会在 attempt 目录保存
`simulator_exit.json`，记录实际返回码、耗时和 stdout/stderr 日志路径。该收据只证明命令退出，
原生结果仍须独立校验，没有收据的历史任务不据此补写退出码。

- 成功任务按缓存规则复用。并行槽位的任务完成记录单独保存，失败后只重跑未完成的任务。
- RoboDojo、OpenWAM 等支持 episode 级续跑：设置 `episode_cache_dir` 后，每个完成前缀绑定
  代码、模型服务、协议、导入证据与 RNG 状态，恢复只跳过已验证的完整 episode。
- `robodojo-roboprobe` 不支持 `batch_cache_dir`：固定 scaffold 的聊天请求不设置逐次 seed，外部服务也未暴露
  可恢复的采样状态。新建 scaffold 不能还原服务 RNG。保留已完成任务，未完成任务从新的 episode 开始。
- 三种续跑记录语义不同，互不替代：异步 API 回执（付费请求前写入）、逐样本/逐任务完成记录、仿真与
  RNG episode 检查点。

## 可靠性策略

- 执行失败与正常的失败 episode 分开记录。进程存活、端口监听或调度器 RUNNING 都不等于评测完成。
- RoboDojo 原生入口抛出未捕获异常后，框架保存导入审计并给清理线程 30 秒退出，仍未退出时写出
  `simulator_imports.failed-exit.json`，保留异常栈与非零退出码。该记录不构成有效 episode，
  这次失败如何计入由下面的“异常回合计为失败”决定。
  Isaac 已加载时，框架也在解释器退出回调中保留错误状态，防止原生关闭过程将异常退出改成成功退出。
- RoboDojo 的 `cuda700_failure_policy` 默认 `error`。显式设为 `score` 时，有界的批次恢复耗尽且失败命令
  自己的日志确认 CUDA 700 后，保留所有已验证的原生结果，其余请求的 episode 记为失败（零回报）并计入
  分母。指标附带 `cuda700_failed_tasks`、`cuda700_failed_episodes`、`native_episodes`，`protocol_complete`
  在缺少原生 episode 时保持 false。只有确认的 CUDA illegal address 才走这条记录，且它先于下面的通用机制判定，
  同一评测里的其他失败按通用机制处理。
- RoboDojo 上游仿真在 `make_toast`、`make_toast_random`、`store_laptop_and_headphones_random` 的后续布局上可能卡住或
  崩溃（RoboDojo issue #10、PR #58），登记在 `_backends/robodojo/known_issues.py`：选中这些任务时启动打印一次提示，
  结果 metadata 写入 `known_simulator_defects`，不改变计分。`simulator_failure_classes`（目前支持
  `vulkan_device_lost`）把 CUDA 700 的记录方式扩展到其他崩溃类型，须显式开启。`simulator_failure_tasks` 决定作用范围，
  默认 `known` 只作用于已知缺陷任务，也可设为 `all` 或任务列表。记录用 `simulator_crash_as_failure_v1`，指标按类型给出
  `accounted_failed_*` 与 `<类型>_failed_*`，结束时打印 `Simulator crash counted as failure: …`。两种证据同时出现时
  CUDA 700 优先，任务开启的崩溃类型同样先于下面的通用机制判定。
- 首次推理（含编译）可能明显更慢，这些事件只解释耗时，不放宽总时限。
- pi0.5 RoboTwin 为每个策略进程提供独立的 Inductor/Triton 路径，满足条件时可独占复用编译缓存，
  不改变 checkpoint 的编译模式、动作分块、预处理或 seed。
- `doctor` 用于检查依赖、资产与锁文件就绪。大规模评测前建议先在目标节点执行短运行以确认 GPU 渲染与推理正常，
  记录实际驱动、运行时、源码与资产。

### 异常回合计为失败

`robotwin2`、`libero`（chat 反馈路线）、`robodojo`、`robodojo-roboprobe` 共用一套机制
（`harness/supervision.py`）：每个原生执行单元在有界次数内必有一个结果——原生结果，或在每次尝试都没有
交出结果（挂起、崩溃、超时、模型 API 放弃）时的一条“异常”记录。异常只由进程的表现判定，从不看分数，
模型正常做失败的回合不会重试，也不会改标。异常回合计为失败并计入分母，评测继续。

| 选项（均为运行期选项，不进入任何阶段或检查点身份） | 默认 | 含义 |
|---|---|---|
| `abnormal_episodes` | `fail` | `raise` 恢复旧行为：任务报错，且拒绝复用已记录的异常回合 |
| `abnormal_attempts` | `2` | 一个单元在判为异常前的失败次数，跨运行累计 |
| `abnormal_streak_limit` | `3` | 同一任务内连续多少个未被更早运行确认的异常回合视为 lane 故障 |
| `abnormal_warn_ratio` | `0.1` | 异常回合占比超过它时在评测结束处追加提醒，该比例从不中止评测 |

| Benchmark | 监督单元 | 异常之后 |
|---|---|---|
| `robotwin2` | 回合（`rollout_chunk_size: 1`） | 封存一条带标记的失败记录，任务继续 |
| `libero`（chat 反馈路线） | 回合（每回合一个原生命令） | 同上，记录不含它没有产生的步数等证据 |
| `robodojo` | 批次（设置 `batch_cache_dir`），否则整个任务 | 原生队列不能跳过批次：任务到此结束，保留已验证的原生前缀，其余回合记为带标记的失败 |
| `robodojo-roboprobe` | 整个任务（不支持 `batch_cache_dir`） | 该任务全部回合记为带标记的失败 |

- 失败次数写在回合存储旁的 `stall-records/<单元>.jsonl`，被杀掉的作业重启后接着数，不从头再来。
- **种类**：`simulator_hang`、`simulator_crash`、`simulator_timeout`。`libero`（chat 反馈路线）与 RoboDojo 在失败命令的日志末尾出现相应标志时还会归类 `api_failure`（智能体的 API 客户端放弃，例如网关重试耗尽后返回 HTTP 422 `gateway_terminal_error`）和 `content_rejected`（供应商内容审核拒绝，HTTP 400 `DataInspectionFailed`）。`robotwin2` 只给出前三种。
- **Lane 故障保护**：异常回合先被扣住，等到同一次执行里出现下一个原生结果（证明 lane 正常）或任务结束时才
  落盘。连续 `abnormal_streak_limit` 个没有被更早运行确认过的异常回合抛出 `LaneFault`，一个都不落盘。
  下一次运行里同样的回合再次失败，才计为失败。`api_failure` 永远不算“被更早运行确认”：网关或模型服务中断时，
  每次运行都以 `LaneFault` 结束，不会把剩余回合变成失败。RoboDojo 的任务在异常单元处结束，没有后续结果可等，
  因此要求本 lane 在本次运行里已经完成过原生批次或任务，或该单元在更早的运行里也失败过，否则同样抛出 `LaneFault`。
- **不属于回合的失败不计数，直接向上抛出**：任务总时限用尽（`DeadlineExhausted`）、评测被取消、框架自身的校验
  报错（身份、协议、封存记录不一致），以及 GPU 资源不足（`ResourcePressure`：失败输出里出现
  `cannot create buffer` 或 `out of memory`）。多个仿真共用一张卡时，立刻在同一张满卡上重试通常还会失败，
  所以这类失败既不重试也不记入次数，由外层在显存空出后重新启动任务（`robotwin2` 尚未区分这一类，
  仍按 `simulator_crash` 计数）。
- **记录**：异常回合的结果行带 `failure_kind`、`accounting_policy: abnormal_episode_as_failure_v1`、
  `native_observation: false`。attempt 目录里有 `episode-NNN-accounted-failure.json`（RoboDojo 为
  `abnormal-accounted-result.json`），含种类、失败次数、错误文本、带 SHA-256 的失败日志副本以及是否被更早的运行
  确认。不补造轨迹、布局或动作。
- **终端输出**：发生时各打印一行（`<任务> episode <n>: <种类> (failed attempt i of n allowed)`、
  `abnormal episode scored as a failure: ...`），lane 上某个任务报错时也立即打印一行。评测结束时，只要存在
  异常回合，就在 stderr 打印 `Abnormal episodes counted as failure: tasks=…, episodes=… (种类=数量…);
  native episodes=…; abnormal ratio=…`，占比超过 `abnormal_warn_ratio` 时再打印一行 `REMINDER`，同时写出
  `<run_dir>/abnormal-episodes.json`，指标附带 `native_episodes`、`abnormal_episodes`、`abnormal_ratio`，
  metadata 附带 `accounting_policy`、`abnormal_episodes`、`scoring_complete`，`protocol_complete` 为 false，
  `claim_level` 为 `evaluation_with_accounted_failures`。没有异常回合时，结果、指标与输出和以前完全一样。
- **续跑与身份**：四个选项都是运行期选项，adapter 的 `version` 没有变化，回合存储与批次缓存的身份、
  `cases`/rollout 阶段身份都不变，此前封存的原生回合继续有效。异常回合封存后与原生回合一样被后续运行复用，
  `abnormal_episodes: raise` 的运行拒绝含异常回合的结果。
- `libero` OSC 路线尚未接入，行为不变：执行失败即任务报错。

## 远程策略

策略可以运行在另一台 GPU 机器上：`worldaakit serve --model <policy>`，评测端模型选项加 `endpoint_url`。
harness 照常连接 `127.0.0.1`，导入审计标记 `origin: remote`。细节与限制见[服务化](serving.md#机器人策略)。

## VidMan / CALVIN

`vidman-calvin` 使用固定版本的官方 CALVIN ABC→D 五任务链闭环协议，兼容声明了 CALVIN 观测和动作端口的策略。配置、隔离环境、SR1–SR5、平均链长与 OXE 的公开材料限制见 [VidMan / CALVIN 手册](benchmarks/vidman-calvin.md)。

## 最小运行样例

以下三个最小样例分别使用 OpenWAM 公开 checkpoint 在 LIBERO、RoboTwin 2.0 和 RoboDojo 上运行单任务、单回合以快速验证环境与通路。CALVIN 场景 D 样例见 [examples/vidman-calvin/README.md](../../examples/vidman-calvin/README.md)。

### 准备数据与权重

在仓库根目录安装核心框架、设置路径，并按 [Benchmark 手册](benchmarks/README.md) 准备仿真资产：

```bash
python -m pip install -e .
python -m pip install -U huggingface_hub
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
```

按需下载公开权重（保留完整 checkpoint 目录，含配置、归一化参数与 tokenizer）：

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-LIBERO \
  --revision 110b07e4d5581c81520a77419cbb0e9371df231b \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO"
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full \
  --revision 04b96af53eeeb111c64631f822efcbb82f4b186e \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full"
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboDojo \
  --revision 2c1302294e3ba8319bbdb2c803b7a27de9292d03 \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
```

使用按回合续跑（`episode_cache_dir`）时，下载权重后执行一次 `python -m worldaakit.harness.download_receipt` 生成下载记录（见 [LIBERO 下载记录](benchmarks/libero.md#下载记录)）。

### 独立运行环境

在对应独立环境中安装上游依赖并执行 `python -m pip install -e /path/to/WorldAAKit`（也可在 YAML 的 `options.environment` 指定解释器绝对路径）：

| 样例 | 模型环境 | Benchmark 环境 |
|---|---|---|
| LIBERO | `worldaakit-openwam`（[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/1204dde1b9e9c232131fc99a3f2c6b78330e7f64#installation)） | `worldaakit-libero-unified`（[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)、MuJoCo、robosuite、EGL） |
| RoboTwin | `worldaakit-openwam`（同上） | `worldaakit-robotwin2`（[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4)、SAPIEN、CuRobo） |
| RoboDojo | `worldaakit-openwam-robodojo`（[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e) `policy/OpenWAM`） | `worldaakit-robodojo`（[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921)、Isaac Sim 5.1、IsaacLab、CuRobo） |

这些环境以及其他机器人环境的固定包清单见 [`environments/robotics`](../../environments/robotics/README_zh-CN.md)。

### 执行最小样例

```bash
bash examples/libero/run_libero_openwam.sh plan
bash examples/libero/run_libero_openwam.sh setup
bash examples/libero/run_libero_openwam.sh doctor
bash examples/libero/run_libero_openwam.sh run
# RoboTwin 与 RoboDojo 分别对应 examples/robotwin2/run_robotwin_openwam.sh 和 examples/robodojo/run_robodojo_openwam.sh
```

完整复现配置见各 Benchmark 手册：[LIBERO](benchmarks/libero.md#配置清单)、[RoboTwin 2.0](benchmarks/robotwin2.md#复现成绩)、[RoboDojo](benchmarks/robodojo.md#复现成绩)。
