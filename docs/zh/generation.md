# 生成类评测

本页按生成接口介绍视频生成配置。WorldAA 的任务分类见[运行手册](benchmarks/README.md#按任务查找)。

视频生成 benchmark 读取 `$WORLDAAKIT_DATA` 下的原始数据，调用随包分发的官方评分实现（版本与许可证记录在
`THIRD-PARTY-NOTICES.md`）。裁判由对应 Benchmark 后端自行托管（通过 `benchmark.options.judge` 配置，见
[接入 Benchmark](adding-a-benchmark.md#裁判)）：权重默认在 `$WORLDAAKIT_MODELS` 下，只在裁判自己的隔离
环境中加载，注册与编排不加载权重。默认位置见[内置模型与 benchmark](catalog.md#数据与权重的默认位置)。

| benchmark | 协议 | 全量 | `--test` |
|---|---|---|---|
| `worldmodelbench-t2v` / `-i2v` | T2V / 首帧 I2V | 各 350 | 各 8 |
| `phyground` | 首帧 I2V | 250 | 8 |
| `vbench2` | T2V，18 维 | 原始 prompt，普通维度 API 1 次（全量 1,420 条）、本地 3 次（全量 3,860 条），Diversity 均为 20 次 | 37（普通 17 维各 1 条 + 首个 Diversity 组 20 条） |
| `physics-iq-verified` / `-original` | I2V | take 1 的 198 条 | 8 |

```bash
CONFIG=examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml
worldaakit suite plan   --config "$CONFIG" --test
worldaakit suite setup  --config "$CONFIG" --test
worldaakit suite run    --config "$CONFIG" --test --preflight
worldaakit suite run    --config "$CONFIG" --preflight        # 全量
```

`--test` 保留生成参数与数据完整性检查，只减少实际处理的样本，WorldModelBench、PhyGround 仍需完整清单。
API 生成与 GPU 评分分机见[分阶段运行](phased-evaluation.md)。

## 数据与裁判

| benchmark | `$WORLDAAKIT_DATA` 下的数据 | 默认裁判与资产 |
|---|---|---|
| WorldModelBench | `worldmodelbench/worldmodelbench.json` 与其中的首帧 | `vila-ewm-qwen2-1.5b`（VILA-EWM：`llm`、`vision_tower`、`mm_projector`），环境 `worldaakit-worldmodelbench` |
| PhyGround | `phyground/prompts/phyground.json`、`first_images/` | `phyjudge-9b`（Qwen3.5-9B + PhyJudge-9B LoRA，FFmpeg 转码、vLLM 推理），默认复用主环境，见[安装与覆盖](benchmarks/phyground.md#环境) |
| VBench2 | `vbench2/VBench2_full_info.json` 与 [完整 prompts 目录](benchmarks/vbench2.md#数据) | 见下表（嵌在官方评分代码内的仪器），独立 LLaVA-NeXT 环境 |
| Physics-IQ | `physics-iq/physics-IQ-benchmark-verified/`、`physics-iq/physics-IQ-benchmark/` | 无模型，需 FFmpeg/ffprobe，环境 `worldaakit-physics-iq` |

裁判用 benchmark 选项 `judge` 更换或配置：`judge: {model: vila-ewm-qwen2-1.5b, options: {checkpoint: ..., environment: ...,
gpus: ...}}`，或 `judge: {model: openai-chat, options: {model: gpt-5}}` 使用支持该后端的 API。多个 benchmark 可以用 YAML 锚点引用同一裁判配置。更换裁判时可使用已有预测重新评分。WorldModelBench 用 VILA 的 `llava`，VBench2 用 LLaVA-NeXT 的同名包，
两者必须在不同环境。环境的安装方法见 [environments](environments.md)。`doctor` 在评分与裁判环境检查
权重分片、tokenizer、检测算子与评分器导入，不会下载或替换缺失资产。

VBench2 的 18 维需要：

| 用途 | 资产 |
|---|---|
| 内容与复杂推理 | LLaVA-Video-7B-Qwen2、SigLIP、Qwen2.5-7B-Instruct，以及 decord、scenedetect |
| 相机与多视角 | CoTracker2、RAFT |
| Human Identity | ArcFace、RetinaFace，以及可用的 Torchvision NMS |
| Human Anatomy | CLIP、YOLO-World 与检测器，以及 LVIS 0.5.3、MMCV NMS |
| Instance Preservation | 官方 LoRA、Qwen2.5-VL-3B-Instruct（旁边需有 `adapter_config.json`），以及 MS-Swift、PyAV、FFmpeg/libx264 |
| Diversity | VGG19 checkpoint |

## 评分口径

- **WorldModelBench**：`total` 0–10 = `instruction_following`（0–3）+ `common_sense.total`（两个 0–1 子项）
  + `physics_adherence.total`（五个 0–1 子项），子项先按视频平均。
- **PhyGround**：`overall` 1–5 = 0.5 × general + 0.5 × physics。general 是 SA、PTV、Persistence 的平均，
  physics 是全部有效“视频 × 定律”分数的平均（排除 `66RC-JlGagg_37_0to136/inertia` 后共 876 个定律对）。
  官方 `not_observed` 不计入均值。解析失败的回复按官方做法换种子重问最多三次，仍失败则明确失败。
  `phyjudge-9b` 启动前先在 CPU 合并基座与 LoRA，模型选项 `merged` 指定可写缓存（首次约 18 GB），多个副本通过
  文件锁共用。自动 PhyJudge 分数不等于论文的人类主榜。
- **VBench2**：18 维先汇总为五个大类，再等权得到 `Total_Score`（0–1）。只有全部维度有效时才输出完整总分，
  缺项不以 0 补齐。Diversity 要求同组视频帧数一致：变长视频在完整时间范围内均匀取帧对齐到同组最短帧数，
  并记录在 `metadata.diversity_temporal_alignment`（这是兼容扩展，不是官方预处理）。某组有被排除的样本时，
  整组不参与 Diversity 评分。
- **Physics-IQ**：评分器固定在 `google-deepmind/physics-IQ-benchmark@d3f3de16`，描述 CSV 随包分发
  （Verified 可选 `prompt_setting: bpp|op|frozen_expanded`）。评分输入按官方要求取前 5 秒、保持原 FPS：
  更长的输出生成独立评分副本，恰好 5 秒直接复用，不足 5 秒明确失败（结果记录 `first5seconds`）。
  Verified 的 I2V 每轮生成 198 条，只使用描述表中的 take 1 输入。真实参考视频仅由评分器读取，
  不作为模型输入。`bpp` 选择随包的最佳实践提示词，不表示自动调用大模型扩写提示词。
  `frozen_expanded` 按样本名加载固定 JSON，校验 `prompt_sha256`。可选负面文本通过通用生成参数传给模型。
  提示词仅改变生成请求，评分仍使用标准场景表，不修改参考视频或评分公式。
  Verified 分数读取 `final_score_view × 100`。上游建议四次独立运行并报告均值与标准差，单次运行只报告单次分数。
  数据准备见 [下载说明](benchmarks/physics-iq.md)，协议见
  [上游 Verified 工作流](https://github.com/google-deepmind/physics-IQ-benchmark#physics-iq-verified-workflow)。

生成失败被明确排除时，`metadata.generation_coverage` 记录样本覆盖率，以及选中、评分、
拒绝、跳过与分组不完整的数量和原因。

## vLLM 裁判的部署

`phyjudge-9b` 由 vLLM 服务：裁判模型的选项 `gpus` 列出可用 GPU，`gpus_per_worker` 决定
每个张量并行副本的卡数（`gpus: "0,1,2,3,4,5,6,7"`、`gpus_per_worker: 2` 即四个 TP=2 的数据并行副本），
`concurrency` 是每副本的并发请求数，`gpu_memory_utilization`、`tensor_parallel_size`、`server_args` 只影响调度，
不进入缓存身份。

## 生成模型

示例配置显式写出模型参数（Wan2.2-5B：121 帧、24 FPS、50 steps、CFG 5、flow-UniPC/shift 5）。
模型参数覆盖 benchmark 的建议值，不强制所有模型使用同一帧数或 FPS。报告结果时应同时记录生成设置。

- **Diffusers 类**（`wan2.2-*`、`cosmos3-*`、`minimax-h3`）：权重默认在
  `$WORLDAAKIT_MODELS/<org>/<name>`，默认在主环境 `worldaakit-core` 运行（Cosmos3 为 `worldaakit-cosmos3`）。
  Cosmos3 需要支持 `Cosmos3OmniPipeline` 的 Diffusers，安全检查器默认关闭（开关进入缓存身份）。
  MiniMax-H3 需要 `MiniMaxH3ModularPipeline`，可用 `gpus_per_worker: 2`。
- **官方后端**：`wan2.2-ti2v-5b-official`、`wan2.2-i2v-a14b-official` 内置固定版本的官方生成代码
  （`Wan-Video/Wan2.2@42bf4cfa`），需要官方格式 checkpoint 与 FlashAttention。`cosmos3-*-official` 调用
  cosmos-framework CLI（`repo` 指向其源码）。
- **LingBot-World 2.0**：`lingbot-world-v2-14b-causal-pretrain` 仅支持 I2V，通过用户自行拉取的上游仓库（`repo`）运行，详见 [LingBot-World 2.0](models/lingbot-world-v2.md)。`checkpoint` 指向原生 DiT，`assets_dir` 提供 T5、VAE 和 tokenizer，默认 40 步、CFG 5、16 FPS、77 帧，`gpus_per_worker` 可设 1/2/4/8（组内 FSDP + Ulysses）。
- **VPP2 Stage-1**（`vpp2-stage1-49f`）：固定版本官方 checkout（`repo`），支持 33 或 49 帧、6 FPS 原生视频预测。`checkpoint` 为 Stage-1 文件，`wan_model_dir` 提供 Wan2.1 I2V 14B 480P 编码器/VAE，环境与完整配置见 [RBench 手册](benchmarks/rbench.md#vpp2-权重与环境)。
- **API**：`seedance2.5`（T2V/I2V），见 [Seedance 2.5](models/seedance25.md)；
  `minimax-h3-fl2va` 连接已有的常驻 SGLang 服务（`base_url`）。
- 任何本地模型都可以在另一台机器上 `worldaakit serve`，评测端加 `endpoint_url`，见[服务化](serving.md)。

运行前请确认权重、依赖与显存满足要求，建议先通过 `--test` 或小样本验证目标环境。
