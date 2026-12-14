# Seedance 2.5 API

模型 ID 为 `seedance2.5`，上游固定为 `doubao-seedance-2-5-260628`。
默认直连火山方舟官方接口 `https://ark.cn-beijing.volces.com/api/v3`：通过 `/contents/generations/tasks` 提交，通过 `/contents/generations/tasks/{id}` 轮询，下载并解码 MP4 后交给对应 Benchmark 裁判。当 `base_url` 指向 `/v1` 兼容网关（不以 `/api/v3` 结尾）时，自动改用 `/video/generations` 协议。

支持 `generation.text_to_video` 与 `generation.image_text_to_video` 两个协议。本地首帧经校验后编码为图片 data URL，尺寸不足时仅对发送副本做等比例放大，原始数据与 prompt 保持不变。

## 环境与密钥

在仓库根目录的主环境中安装核心包（PyAV 与 Pillow 已包含在基础依赖中，无需额外 extra）：

```bash
python -m pip install -e .
# 若尚无 .env，复制模板并填写令牌：
cp -n .env.example .env
```

`.env` 内容示例：

```dotenv
SEEDANCE_API_KEY=your-api-key
SEEDANCE_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
```

- `.env` 已被 Git 忽略。`worldaakit` 启动时自动读取当前目录的 `.env`（也可用 `--env-file PATH` 指定），已有 Shell 环境变量优先。
- 在 Python 中直接调用 `EvaluationRunner` 时，先调用 `worldaakit.cli.load_env()` 或自行导出环境变量。
- 接口地址优先级：模型选项 `base_url` > `SEEDANCE_BASE_URL` > 官方默认地址。凭证变量名可通过 `api_key_env` 修改。**请勿将令牌写入 YAML、模型 `options` 或 `parameters`。**
- 任务缓存键包含接口地址，切换服务地址后会作为新任务提交并计费。

## 输入首帧尺寸

[官方图片要求](https://docs.volcengine.com/docs/ark/video-generation-tutorial?lang=zh&redirect=1)规定宽、高均为 300–6000 像素，宽高比 0.4–2.5。当本地文件或 Base64 首帧小于该下限时（例如 WorldModelBench 的 320×180 首帧），适配器按整数倍、LANCZOS 等比例放大至两边均 ≥300 像素（如 320×180 → 640×360）并以 PNG 提交，不裁剪、不改写源文件。合格图片保留原始字节。HTTPS 图片由服务端直接读取。

原始/提交尺寸与重采样方式记录在任务回执、`video.json` 及预测 provenance 的 `reference_image` 字段中。普通尺寸参数错误不会被归类为内容审核拒绝。

## 默认推理配置

上游接口参考：[官方教程](https://docs.volcengine.com/docs/ark/seedance-2-5) · [创建任务 API](https://docs.volcengine.com/docs/82379/1520757?lang=zh)

| 参数 | 默认值 |
|---|---|
| `resolution` | `720p` |
| `ratio` | `adaptive`（I2V 保持首帧比例） |
| `duration` | `null`（省略字段，使用服务端默认时长，不接受 `-1`） |
| `seed` | `-1`（随机，覆盖 Benchmark 的固定 seed 建议） |
| `generate_audio` | `true` |
| `watermark` | `false` |

- 闭合参数 schema 会自动过滤本地扩散模型专有建议值（steps、CFG、fps、宽高、negative prompt 等）。用户显式传入不支持参数时将报错。
- 实际请求参数、服务端返回参数、解码后的尺寸、帧率、时长与音轨信息均记录在 `video.json` 和预测 provenance 中。适配器不会为适配 Benchmark 而裁剪、补帧或变速。

### 各评测入口的时长说明

- **WorldModelBench / PhyGround**：默认省略 `duration` 使用服务端返回时长，报告结果时应注明所用接口、默认配置与实际输出时长。
- **Physics-IQ**：只评前 5 秒且短于 5 秒直接报错，因此 [physics-iq-seedance2.5-verified.yaml](../../../examples/physics-iq-verified/physics-iq-seedance2.5-verified.yaml) 显式设置 `model.parameters: {duration: 5, seed: -1}`（由服务端随机选择 seed）。

## 公开配置与 CPU/GPU 分机

可直接使用 [WorldModelBench](../../../examples/worldmodelbench/worldmodelbench-seedance.yaml)、[PhyGround](../../../examples/phyground/phyground-seedance.yaml) 或 [VBench 2.0](../../../examples/vbench2/vbench2_seedance2.5.yaml) 示例配置。生成阶段仅需 CPU 与 API 密钥，评分阶段可移至 GPU 节点运行（详见 [分阶段运行](../phased-evaluation.md)）：

```bash
CONFIG=examples/phyground/phyground-seedance.yaml
# 1. 检查计划（不提交 API 请求）
worldaakit suite plan --config "$CONFIG" --test --skip-score
# 2. 在 CPU 节点提交生成任务；重复执行可续跑，已接受任务不重提
worldaakit suite run --config "$CONFIG" --test --skip-score
# 3. 将 output_dir 复制到 GPU 节点执行评分
worldaakit suite doctor --config "$CONFIG" --test --score-from outputs/phyground-seedance
worldaakit suite run --config "$CONFIG" --test --score-from outputs/phyground-seedance
```

全量运行移除 `--test`。每个运行单元保留 `scorecard.json` / `result.json`，逐样本脱敏错误保存在 `evidence/inference-errors.json`。

### VBench 2.0 采样与预算

Seedance 2.5 的 `vbench2` 配置覆盖全部 18 维（普通 17 维每条 1 个视频，Diversity 每条 20 个，全量共 1,420 个，`--test` 覆盖 17 维各 1 条 + 首个 Diversity 20 条，共 37 条）。详见 [VBench 2.0 手册](../benchmarks/vbench2.md#例子)。

如只需 17 条轻量验证，可在配置副本中设置 `benchmark.options.test_diversity: false` 再传 `--test`（此时跳过 Diversity 维度及 Creativity/`Total_Score` 汇总）。

## 并发、限速与续跑

以下选项写在 `model.options` 中：

| 参数 | 默认值 / 含义 |
|---|---|
| `concurrency` | `1`，并行任务数（含轮询与下载） |
| `submit_interval_seconds` | `5` 秒，所有 worker 共享的 POST 最小间隔 |
| `max_new_tasks` | 不限，本轮允许新提交的任务预算，`0` 表示仅恢复已接受任务 |
| `request_timeout_seconds` | `120`，单次 HTTP 请求超时 |
| `poll_interval_seconds` | `10`，单任务状态轮询间隔 |
| `poll_timeout_seconds` | `1800`，本轮查询总期限 |
| `retry_interval_seconds` / `max_retries` | `30` 秒 / `5` 次（不含初次请求） |
| `cache_dir` | 默认 `output_dir/.state/seedance25`，保存任务回执 |
| `retry_failed_samples` | `false`，单样本普通错误时继续其余任务，后续续跑补齐失败项 |
| `retry_unknown_submissions` | `false`，是否允许续跑时重提无任务 ID 的未知提交 |
| `continue_on_submission_timeout` | `false`，提交超时时继续其余样本 |
| `skip_timeouts` | `false`，是否将明确超时持久化为评分排除 |

- 每条任务回执带文件锁，防止多进程同时处理同一任务。保留回执目录重跑会自动复用成功视频、恢复运行中任务并跳过已记录的明确排除项。
- **开启 `retry_failed_samples: true`**：单个样本的网络/超时/HTTP/生成/下载失败仅记录 `retry_on_resume`，本轮继续其他样本，整轮结束时返回未完成状态。续跑时只补齐未完成项（终态失败且非审核拒绝的任务备份旧回执为 `operation.failed-*.json` 后重提，可能再次计费，明确审核拒绝始终永久跳过）。
- **过载重试**：GET/下载对网络错误、429、5xx 重试。POST 仅对 429 重试，经 `/v1` 兼容网关时还对明确标识系统过载的 503（`system_memory_overloaded` / `system_cpu_overloaded` / `system_disk_overloaded`）重试。
- **未知提交风险**：没有任务 ID 的提交可能已在服务端计费。默认关闭 `retry_unknown_submissions`，显式开启后续跑会先将旧回执备份为 `operation.unknown-*.json` 再重提（受 `max_new_tasks` 与并发控制）。
- 下载先写临时文件并经完整解码校验后才落盘为 MP4，下载失败保留任务 ID。

## 内容审核拒绝与评分备注

依据[官方错误码说明](https://docs.volcengine.com/docs/ark/error-codes?lang=zh)，适配器仅识别 `models/seedance2p5.py` 中 `CONTENT_REJECTION_CODES` 定义的结构化审核拒绝（含真人隐私与版权限制），以及 `/v1` 网关内嵌的官方审核错误码/完整错误句，不会因普通文本包含敏感词而误判跳过。

- 审核拒绝记录随回执持久化，续跑不重提。评分阶段在其余成功样本上打分，拒绝样本不计入分母、不计零分。
- `result.json` 的 `metadata.generation_coverage` 记录选定/实评/拒绝数量、覆盖率、拒绝 ID、错误码与原因，超时排除记在独立的 `skipped_cases`。
- `--skip-score` 成功意味着所有样本均已成功、明确审核拒绝或按策略超时跳过，随后即可用 `--score-from` 评分。普通未完成样本必须补齐后方可评分。
