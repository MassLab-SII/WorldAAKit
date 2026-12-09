# 视觉理解与问答评测

视觉理解与静态规划属于 T1 世界基础理解任务。这类评测将图像、视频和问题按统一 `chat` 协议发送给被测模型，再依据参考答案或规则评分，只需标准的 `cases → predict → evaluate` 流程。涉及交互探索的世界模型任务见 [World-in-World](benchmarks/world-in-world.md)。

## 涵盖的静态理解与问答 Benchmark

| Benchmark ID | 默认 split | 题数 | 说明 |
|---|---|---:|---|
| `video-mme-v2` | `test` | 3,200 | 长视频多维理解（800 组 × 4 题） |
| `physbench` | `full` | 9,978 | 剔除 24 道异常题后的公开有答案子集 |
| `cv-bench` | `test` | 2,638 | 2D/3D 视觉中心评测 |
| `embspatial-bench` | `test` | 3,640 | 具身空间关系问答 |
| `pio` | `all`（S1/S2） | 500 | S1/S2 视觉定位（不含 S3） |
| `clevrer` | `validation` | 76,368 | 物理因果与反事实推理（不含无答案 `test`） |
| `mmsi-bench` | `test` | 1,000 | 多图空间推理 |
| `vsi-bench` | `full` | 5,130 | 视频空间智能 |
| `vlabench-static` | `vlm_evaluation_v1.0` | 4,500 | 非交互式技能序列规划 |

各 Benchmark 的固定数据源、目录布局和细则见 [Benchmark 手册](benchmarks/README.md)。

## 数据准备

上述 9 项标准化问答与静态规划任务各自在所属后端提供独立的数据准备入口 `python -m worldaakit.benchmarks._backends.<module>.data`：

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
python -m worldaakit.benchmarks._backends.cv_bench.data download
python -m worldaakit.benchmarks._backends.mmsi_bench.data download
python -m worldaakit.benchmarks._backends.mmsi_bench.data prepare
python -m worldaakit.benchmarks._backends.mmsi_bench.data validate
```

- `download`：拉取各 Benchmark 固定版本（revision）的官方发布文件。`cv-bench` 下载后可直接从官方 Parquet 运行。
- `prepare`：解包媒体并生成题目与答案分离的 manifests。
- `validate`：校验样本数量、ID、媒体完整性以及答案隔离。

数据不会在 `worldaakit run` 期间自动下载，已有准备完毕的数据可通过 benchmark 的 `data` 选项直接指向。

## 使用本地 VLM

控制环境安装 `pip install -e .`，模型侧按独立环境准备依赖（参考 [模型与评分环境](environments.md)）。

单组合 CLI 示例（以 `cosmos3-edge` × `physbench` 为例）：

```bash
worldaakit plan --model cosmos3-edge --benchmark physbench
worldaakit doctor --model cosmos3-edge --benchmark physbench
worldaakit run --model cosmos3-edge --benchmark physbench \
  --model-option gpus='[0]' --benchmark-option split=val \
  --benchmark-option limit=8 --output-dir outputs/physbench-local
```

各任务在 `examples/<benchmark-id>/` 下提供即用的 YAML 配置（如 `edge.yaml`、`cosmos3-edge.yaml`），直接通过标准 `worldaakit` CLI 运行：

```bash
export QA_CHECKPOINT=/path/to/model-checkpoint
export QA_ENV=/path/to/model-environment
export WORLDAAKIT_DATA=/path/to/worldaakit_data
worldaakit suite plan --config examples/cv-bench/edge.yaml --test
worldaakit suite run  --config examples/cv-bench/edge.yaml --test   # 真实小样本检查
worldaakit suite run  --config examples/cv-bench/edge.yaml          # 运行当前 split 全量
```

默认以 BF16 推理，不做量化或 CPU/disk offload，输入帧数、分辨率与生成预算不随 `--test` 缩水。视频默认取 32 个含首尾的均匀采样帧（最长边 768、JPEG quality 90）。`vlabench-static` 保留原始 PNG 双图（原图、编号图）不做缩放或重编码。

## 使用 OpenAI 兼容接口

`openai-chat` 的 `base_url` 指向原生 OpenAI 兼容 `/v1/chat/completions` 接口，`model` 为服务端模型名。视频由 adapter 采帧后发送。

在仓库根目录保存 `my-cv-bench.yaml`：

```yaml
name: cv-bench-api
output_dir: ./outputs/cv-bench-api
models:
  - id: openai-chat
    endpoint: default
    options:
      base_url: https://your-provider.example/v1
      model: your-vision-model
      api_key_env: VISION_API_KEY
    parameters:
      temperature: 0
      max_tokens: 512
benchmarks:
  - id: cv-bench
    options:
      prompt_style: benchmark-v2
```

配置 `VISION_API_KEY` 后运行：

```bash
worldaakit suite plan --config my-cv-bench.yaml --test
worldaakit suite run --config my-cv-bench.yaml --test
```

供应商扩展字段通过 `extra_body` 传入。若连接 `worldaakit serve` 暴露的服务，请使用模型选项 `endpoint_url`（见 [远程模型服务](serving.md)）。

## 协议、评分口径与推理参数

- **统一 `chat` 协议**：消息中的文本、图像与视频引用按原题面排序，媒体通过独立 artifacts 传输（索引从 0 开始）。原始回复和输入轨迹均写入预测记录。
- **推理参数**：`enable_thinking` 为模型选项，`max_tokens` 为模型 `parameters`（常规问答建议 `512`，静态规划建议 `1024`）。未闭合的 thinking 不视为最终答案，超上下文或解码错误按任务失败处理，不生成伪预测。
- **可切换的评分版本**（仅影响 `evaluate` 阶段缓存，可复评）：

| 选项 | 默认值 | 可选历史回放版本 |
|---|---|---|
| `choice_score_protocol` | `explicit_final_choice_v2` | `legacy_upstream_v1` |
| `mmsi_score_protocol` | `author_regex_v2` | `legacy_author_regex_v1`、`nvidia_release_rule_v1` |
| `vsi_score_protocol` | `nvidia_source_10pt_le` | `official_code_11pt_le`、`paper_formula_10pt_lt` |
| `scoring_protocol`（VLABench） | `vlabench-four-metrics-string-entity-ids-v2` | `upstream-v1` |

- `mmsi-bench` 以上各版本均为规则评分，不调用 LLM 裁判。
- `pio` 的 `bbox_output_space` 默认为 `per_axis_1000`，由评分侧按声明转换至归一化坐标。
- `physbench` 报告官方读答正确率 `metrics.official_accuracy`（%）与严格解析正确率 `metrics.strict_accuracy`（%），并按 domain / subtype / ability / mode 分组统计。

## 统一比例子集

九项标准化问答与静态规划入口支持统一的比例抽样与固定子集选项：

```yaml
benchmark:
  id: clevrer
  options:
    data: ${WORLDAAKIT_DATA}/clevrer
    sample_ratio: 0.1
    sample_seed: 2024
    selection: full
```

- `sample_ratio`：`(0, 1]` 内的有限数，默认 `1.0`。
- `sample_seed`：非负整数，默认 `2024`。
- `selection`：默认 `full`。执行顺序为先选 `split`，再应用 `selection` 固定子集，最后按 `sample_ratio` 无放回抽样。

### 抽样单位

| 入口 | 比例作用的最小单位 |
|---|---|
| `video-mme-v2` | 视频组（每组保留完整 4 题） |
| `clevrer` | 场景（保留该场景全部问题与选项） |
| `vlabench-static` | 完整 episode（保留双图与技能序列） |
| `physbench`、`cv-bench`、`embspatial-bench`、`pio`、`mmsi-bench`、`vsi-bench` | 单题（保留该题全部媒体与选项） |

抽样采用独立的 `random.Random(sample_seed)` 无放回抽取 `max(1, floor(单位数 × sample_ratio))` 个单位，随后恢复源顺序。抽样完全不读取答案。类别缺失时遵循原有聚合规则（不伪造缺失维度的宏平均）。

### 可选固定子集（`selection`）

以下 preset 用于快速回归，**不等同于作者官方 split**：

| 入口 | `selection` | 固定候选集 |
|---|---|---|
| `video-mme-v2` | `canary` | 覆盖型子集：16 视频、64 题 |
| `video-mme-v2` | `pilot` | 固定哈希子集：80 视频、320 题 |
| `clevrer` | `canary` | validation 四个分区各取 8 个场景，共 32 场景 |
| 全部九个入口 | `full` | 当前 split 全部候选单位 |

### 命令行与复现标记

在 YAML 的 `benchmark.options` 中写入 `sample_ratio` / `sample_seed` / `selection`，或通过标准单组合 CLI 传入：

```bash
worldaakit run --model cosmos3-edge --benchmark clevrer \
  --benchmark-option sample_ratio=0.1 --benchmark-option sample_seed=2024
worldaakit run --model cosmos3-edge --benchmark video-mme-v2 \
  --benchmark-option selection=pilot --benchmark-option sample_ratio=0.5 --benchmark-option sample_seed=2024
worldaakit suite plan --config examples/cv-bench/edge.yaml
```

- `sample_ratio`、`sample_seed` 与 `selection` 均属于 `cases` 作用域选项，变更会更新缓存身份。结果 `metadata.selection` 记录选中与实际评分样本 ID 及其 SHA-256，子集评测会标记 `partial_dataset: true`。
