# 第一次真实评测：Cosmos 3 Edge × CV-Bench

这个教程将本地多模态模型 `cosmos3-edge` 接到 `cv-bench`，通过统一 `chat` 协议评测视觉选择题。先用 `--test` 验证小样本推理与评分，再跑完整 2,638 题。

## 1. 准备数据、权重和环境

示例使用 Conda 环境 `worldaakit-core` 启动推理进程，安装 `hf` extra 与 `transformers>=5.17.0` 即可，见[安装指南](installation.md#本地-hugging-face-模型)与 [Edge 基础权重](benchmarks/README.md#edge-基础权重)。另需 NVIDIA GPU 与足够的权重和数据存储空间。

```bash
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
worldaakit catalog show --model cosmos3-edge
worldaakit catalog show --benchmark cv-bench
```

默认布局：

```text
$WORLDAAKIT_DATA/cv-bench/
$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge/
```

按 [CV-Bench 手册](benchmarks/cv-bench.md)准备官方数据集与 `nvidia/Cosmos3-Edge` 权重。如果实际位置不同，在配置中显式写 `checkpoint` 或 `data`。

## 2. 选择示例配置

[CV-Bench 示例](../../examples/cv-bench/cosmos3-edge.yaml) 通过 `chat` 端点调用 `cosmos3-edge`，使用 `benchmark-v2` 提示词。默认配置为 `environment: worldaakit-core`、`gpus: [0, 1, 2, 3, 4, 5, 6, 7]`、`gpus_per_worker: 1`，每卡一个副本，分别处理不同题目。单卡运行时将 `gpus` 改为 `[0]`，保留推理环境设置。详见[配置指南](configuration.md)。

## 3. 检查兼容性与依赖

```bash
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
worldaakit suite setup --config examples/cv-bench/cosmos3-edge.yaml
worldaakit suite doctor --config examples/cv-bench/cosmos3-edge.yaml
```

`suite plan` 会显示每个组合的状态、原因与运行目录。该目录中的 `plan.json` 记录端点绑定和阶段。
`doctor` 会检查模型环境、数据和权重等声明的依赖。`needs_setup` 表示还要准备依赖，根据报告里的具体路径或导入错误处理，再继续运行。

## 4. 跑通小样本

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight --test
```

成功后，打开终端返回的 suite 运行目录：

```text
outputs/
└── cv-bench-cosmos3-edge-test-<时间>/
    ├── run.json
    └── cells/cosmos3-edge--cv-bench/
        ├── scorecard.json
        ├── result.json
        ├── artifacts/
        └── evidence/
```

在 `result.json` 检查 `accuracy`、逐样本记录和覆盖率。

## 5. 跑全量或拆开执行

去掉命令中的 `--test` 即可评测全部 2,638 题。完整评测的加权准确率见 `metrics.official_combined_accuracy`。

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

沿用同一输出目录时，已有样本按 ID 复用，其余样本继续生成；需要独立全量运行时请使用新的输出目录。
如果预测和评分使用不同机器：

```bash
# 预测机器
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --skip-score

# 搬移预测运行目录后，在评分机器运行；路径换成搬移后的目录
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml \
  --score-from /transferred/cv-bench-cosmos3-edge
```

保持模型、参数、样本配置一致，只改变 GPU、环境或逻辑根路径可以继续复用。
交接物和匹配规则见[分阶段运行](phased-evaluation.md)。

## 6. 换成自己的模型

如果模型已在[集成目录](catalog.md)中提供兼容的 `chat` 端点（例如 `cosmos3-edge` 或 `hy-embodied-vlm-1.0-a3b`），只需更换 `model.id` 与相应模型选项。
对于外部基模 API 或本地 vLLM/SGLang 服务，使用通用入口 `openai-chat`，通过 `base_url`、`model` 和 `display_name` 区分具体模型。
对于未单独注册尺寸或名称的标准本地 Transformers 多模态权重，使用通用入口 `hf-chat`，通过 `checkpoint` 和 `display_name` 区分不同权重。
若加载或推理逻辑特殊、需要自定义适配，从[接入模型](adding-a-model.md)实现 `CHAT`。

要评测视频生成模型，选择 `worldmodelbench-i2v`、`worldmodelbench-t2v`、`phyground` 或 `vbench2` 并准备对应裁判环境。
完整示例中所需的环境变量在[示例索引](../../examples/README_zh-CN.md)说明，具体评分口径见[生成类评测](generation.md)。
