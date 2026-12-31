<div align="center">

# WorldAAKit

[![WorldAA 榜单](https://img.shields.io/badge/WorldAA-Leaderboard-0D9488?style=flat-square)](https://worldaa.sii.sh.cn/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13258-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.13258)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-2563EB?style=flat-square)](LICENSE)

[English](README.md) | **🌐 简体中文**

[🚀 快速开始](#quickstart) · [🧭 评测赛道](#tracks) · [🔌 契约](#protocols) · [📋 目录](docs/zh/catalog.md) · [🧪 配置示例](examples/README_zh-CN.md) · [📖 文档](docs/zh/index.md) · [✒️ 引用](#citation)

</div>

---

**WorldAAKit** 是 [**WorldAA**（World Artificial Analysis）](https://worldaa.sii.sh.cn/)的开源评测工具包，面向**四大任务类别（T1–T4）**、**八个能力维度（C1–C8）**与**五类模型范式**（`VLM`、`Video`、`GWM`、`WAM`、`VLA`）提供统一评测框架。模型和 Benchmark 各自声明支持的契约，框架在运行前自动判定兼容性，并完成隔离环境调度、按样本续跑与基于哈希校验的可追溯结果记录。

<table>
  <tr>
    <th width="50%">WorldAAKit 核心架构（6:19）</th>
    <th width="50%">模型接入与评测实战（5:56）</th>
  </tr>
  <tr>
  <td>

https://github.com/user-attachments/assets/f3f5cb9d-9dd9-4d4e-bf8e-7d0a556c65cf

  </td>
  <td>

https://github.com/user-attachments/assets/171447ad-fc94-44d2-8735-cda4ed1e8eb9

  </td>
  </tr>
</table>

<p align="center">
  <img src="assets/worldaa-overview.png" alt="WorldAA 跨范式评测框架与 WorldAAKit 架构总览" width="100%" />
  <br />
  <sub><em>WorldAA 跨范式评测框架（T1–T4、C1–C8）与 WorldAAKit 执行核心总览。</em></sub>
</p>

## ✨ 特性

- 🎯 **一种接入方式覆盖四类评测。** 世界基础理解、生成、交互式世界响应和闭环控制使用同一套声明与调用。
- 🧩 **两侧独立接入，按契约增量适配。** 模型和 Benchmark 各自在自己的 adapter 中适配所需契约。新增契约时，单独定义契约，只在需要支持它的插件中添加对应实现。已有路线继续可用，框架沿用同一套匹配与执行逻辑。
- 🏛️ **保留官方口径。** Benchmark 可以在自己的 backend 中复用官方仿真器、评测程序和裁判，依赖装在独立的运行环境里；采用开源替代裁判的路线会在对应手册与结果元数据中单独标明。
- 🔁 **结果可追溯、可续跑。** 每次运行保存逐样本预测、评分依据和来源信息。中断后按样本 ID 复用已有预测。

## ⚙️ 工作方式

<p align="center">
  <img src="assets/worldaakit-architecture.png" alt="WorldAAKit 架构：Benchmark 插件、WorldAAKit 核心、模型插件与运行记录" width="92%" />
  <br />
  <sub><em>WorldAAKit 架构：共享契约通过统一核心连接独立的 Benchmark 插件与模型插件。</em></sub>
</p>

- **离线评测**逐个样本调用 `predict`。例如 CV-Bench 把图像和题目发给模型，再对照标准答案计算准确率。
- **闭环评测**由 Benchmark 的 `rollout` 驱动环境。仿真器给出观测，模型返回动作，循环到 episode 结束。调用模型用的仍是同一个接口。
- **独立接入**依靠双方对同一份[契约](#protocols)的声明。模型实现几份契约，Benchmark 接受几份契约，有一份相同就能评测。例如 `pi05` 实现 LIBERO、RoboTwin 和 RoboDojo 的契约，`robodojo` 同时接受机器人策略和带工具调用的对话模型。
- **裁判是评分的一部分。** 需要裁判模型的 Benchmark 在自己的 backend 里加载或调用它，框架只负责把被测模型的输出交给 Benchmark。

<a id="tracks"></a>

## 🧭 可以评测什么

WorldAA 通过**四大任务类别（T1–T4）**与**八个能力维度（C1–C8）**组织跨范式评测，涵盖视觉质量、设定与控制遵循、世界状态表征、时序动态演化、物理推理与合理性、因果与反事实推理、世界状态一致性以及目标达成与下游效用（详见[任务与能力分类](docs/zh/benchmarks.md)）。

| WorldAA 任务类别 | 核心问题 | 代表性 Benchmark |
|---|---|---|
| **T1** 世界基础理解 | 世界是什么样的？ | [Video-MME-v2](docs/zh/benchmarks/video-mme-v2.md)、[CV-Bench](docs/zh/benchmarks/cv-bench.md)、[VSI-Bench](docs/zh/benchmarks/vsi-bench.md)、[PhysBench](docs/zh/benchmarks/physbench.md) |
| **T2** 世界生成与未来预测 | 世界将如何演化？ | [VBench 2.0](docs/zh/benchmarks/vbench2.md)、[WorldModelBench](docs/zh/benchmarks/worldmodelbench.md)、[PhyGround](docs/zh/benchmarks/phyground.md)、[Physics-IQ](docs/zh/benchmarks/physics-iq.md) |
| **T3** 交互式世界响应 | 给定外部干预后，世界如何响应？ | [StEvo-Bench](docs/zh/benchmarks/stevo.md)、[WBench](docs/zh/benchmarks/wbench.md)、[RBench](docs/zh/benchmarks/rbench.md)、[World-in-World](docs/zh/benchmarks/world-in-world.md) |
| **T4** 动作推断、规划与应用效用 | 智能体应如何行动以达成目标？ | [RoboDojo](docs/zh/benchmarks/robodojo.md)、[RoboTwin 2.0](docs/zh/benchmarks/robotwin2.md)、[LIBERO](docs/zh/benchmarks/libero.md) |

> [!NOTE]
> 任务归类由 Benchmark 的评测口径决定，与模型类型无关。同一个图生视频模型既可以在 PhyGround 中预测场景演化（**T2**），也可以在 RBench 中生成指定操作后的世界响应（**T3**）。

全部模型和 Benchmark 见[内置目录](docs/zh/catalog.md)，各 Benchmark 的数据准备与运行步骤见[运行手册](docs/zh/benchmarks/README.md#按任务查找)。

<a id="quickstart"></a>

## 🚀 快速开始

### 1. 安装并自检

需要 **Python 3.10+**。在仓库根目录运行，不需要 GPU：

```bash
git clone https://github.com/MassLab-SII/WorldAAKit.git
cd WorldAAKit
python -m pip install -e .
```

```bash
worldaakit run --model mock --benchmark mock --output-dir outputs/quickstart
```

终端会报告 `exact_match: 1.0`，并打印保存结果的目录。遇到环境问题见[安装指南](docs/zh/installation.md)，逐步讲解见 [CPU 教程](docs/zh/quickstart.md)。

### 2. 查看能评测哪些组合

查看所有可评测的模型与 Benchmark 组合，或在加载权重前检查单个组合的契约匹配与依赖状态：

```bash
worldaakit catalog matrix
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
```

`plan` 不启动模型，只返回该组合的就绪状态（`runnable`、`needs_setup`、`blocked` 或 `not_applicable`）及缺失项说明，详见[命令行参考](docs/zh/cli.md)。

### 3. 配置数据与权重目录

从模板创建 `.env`，已有文件时直接编辑：

```bash
cp -n .env.example .env
```

```dotenv
WORLDAAKIT_DATA=/path/to/worldaakit_data
WORLDAAKIT_MODELS=/path/to/worldaakit_models
```

建议使用绝对路径。`worldaakit` 从当前目录读取 `.env`，详见[路径配置](docs/zh/configuration.md#路径与变量展开)。

### 4. 第一次真实评测：Cosmos 3 Edge × CV-Bench

示例默认将 CV-Bench 全部 2,638 题分配到 8 张 NVIDIA GPU 上，每卡一个模型副本。单卡运行时将 YAML 中的 `gpus` 改为 `[0]`。先按 [CV-Bench 手册](docs/zh/benchmarks/cv-bench.md)准备 Python 环境、数据和模型权重，然后运行[示例配置](examples/cv-bench/cosmos3-edge.yaml)：

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

运行结束后，在对应组合的 `result.json` 中查看 `official_combined_accuracy`。如需先跑小样本，可在上面的命令中加 `--test`。更多组合见[评测示例](examples/README_zh-CN.md)。

### 💡 常用运行方式

| 需求 | 做法 |
|---|---|
| **调用已部署的模型或商业 API** | 用 `worldaakit serve` 部署本地模型，或通过模型插件连接远程服务。[模型服务](docs/zh/serving.md) · [多模态 Chat API](docs/zh/understanding.md) · [模型专项指南](docs/zh/models/README.md) |
| **推理与评分使用不同机器** | 在第一台机器上使用 `--skip-score` 保存预测或仿真结果，将运行目录复制到评分机，再用 `--score-from DIR` 评分。[分阶段运行](docs/zh/phased-evaluation.md) |
| **运行中断后继续** | 在同一 `output_dir` 重新运行，按样本 ID 复用有效预测。修改提示词或生成参数做对照实验时，请换一个输出目录。[续跑规则](docs/zh/results.md) |
| **同一架构评测不同权重** | 模型 ID 不变，用 `checkpoint` 选项指定权重，用 `--display-name` 在结果中区分。 |

<a id="protocols"></a>

## 🔌 契约

契约（代码中的 `Protocol`）是模型与 Benchmark 之间一种调用的完整定义：输入、输出和语义。它是两侧唯一共享的东西。

| 概念 | 是什么 | 例子 |
|---|---|---|
| **契约** | 一种调用的完整定义，名字全局唯一 | `generation.text_to_video` |
| **模型** | 一个 ID，加上它实现的契约。权重通过选项传入 | `pi05` 配合 `checkpoint` |
| **Benchmark** | 一个 ID，加上它接受的契约，以及数据、流程和评分 | `robodojo` |

> [!IMPORTANT]
> **规则只有一条：** 模型与 Benchmark 声明同一契约，且模型提供该契约所需的全部能力标志时，这个组合就能评测。框架不检查模型 ID 或 Benchmark ID，不维护逐组合的适配表，也不在契约之间自动转换。

### 📦 内置契约

| 前缀 | 模型做什么 | 契约 |
|---|---|---|
| `chat` | 根据多模态对话回答文字或调用工具 | `chat` |
| `generation.` | 生成图像或视频 | `text_to_image`、`text_to_video`、`image_text_to_video`、`image_text_to_image`、`video_text_to_video`、`video_text_reference_to_video`、`camera_to_video`、`action_to_video`、`worldolympiad.chunked_rollout` |
| `robot.<环境>.` | 在机器人环境中根据观测输出动作 | `libero.osc_pose`、`libero.osc_pose_joints`、`robotwin.joint`、`robotwin.eef`、`robodojo.joint`、`robodojo.eef`、`calvin.rel_eef`、`calvin.feedback` |
| `service.` | 提供官方评测程序自己访问的服务 | `openai_chat_completions` |

前缀只用于分组，匹配时比较完整的名字。定义位于 [`src/worldaakit/protocols/`](src/worldaakit/protocols/)，插件也可以发布自己的契约。

### 📝 声明契约

模型和 Benchmark 的写法相同：一份契约用 `protocol`，多份用 `protocols`。

```python
from worldaakit.adapter import ModelAdapter
from worldaakit.protocols import DEMO_ECHO


class MockModel(ModelAdapter):
    id = "mock"
    protocol = DEMO_ECHO

    def predict(self, request):
        return {"answer": str(request.inputs["prompt"].data)}
```

接受多份契约的 Benchmark，以 `robodojo` 为例：

```python
from worldaakit.protocols import CHAT, ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT

protocols = (
    ROBOT_ROBODOJO_JOINT,
    ROBOT_ROBODOJO_EEF,
    CHAT.flags("image", "multi_image", "interleaved", "multi_turn", "tools", "usage"),
)
```

常量名与契约名对应：`robot.robodojo.joint` 是 `ROBOT_ROBODOJO_JOINT`。几份契约都匹配时，用 `--protocol` 指定其中一份。完整说明见[核心概念](docs/zh/concepts.md)。

## 🧩 接入自己的模型或 Benchmark

| 接入对象 | 需要做什么 |
|---|---|
| **新模型** | 在 `src/worldaakit/models/` 声明实现的契约，实现 `predict(request)`，返回契约规定的输出。[模型接入指南](docs/zh/adding-a-model.md) |
| **新 Benchmark** | 在 `src/worldaakit/benchmarks/` 声明接受的契约，实现 `cases()` 和 `evaluate()`。多轮或闭环任务另外实现 `turns()` 或 `rollout()`。[Benchmark 接入指南](docs/zh/adding-a-benchmark.md) |
| **新环境或新的调用形态** | 在 `src/worldaakit/protocols/` 增加一份契约定义，不需要修改匹配或执行逻辑。 |

通过 CLI 生成插件骨架：

```bash
worldaakit new model my-model
worldaakit new benchmark my-benchmark
```

包内插件自动发现，仓库外的插件通过 Python entry point 注册。官方评测代码和特殊依赖留在插件自己的 backend 与运行环境中。

## 📚 文档

| 主题 | 入口 |
|---|---|
| **安装与第一次评测** | [安装](docs/zh/installation.md) · [CPU 教程](docs/zh/quickstart.md) · [第一次真实评测](docs/zh/first-evaluation.md) · [模型与评分环境](docs/zh/environments.md) |
| **日常使用** | [评测工作流](docs/zh/workflow.md) · [Suite 与配置](docs/zh/configuration.md) · [命令行](docs/zh/cli.md) · [结果与续跑](docs/zh/results.md) |
| **按评测类型与模型** | [世界基础理解](docs/zh/understanding.md) · [图像与视频生成](docs/zh/generation.md) · [机器人](docs/zh/robotics.md) · [模型专项指南](docs/zh/models/README.md) · [Benchmark 手册](docs/zh/benchmarks/README.md) |
| **开发** | [核心概念](docs/zh/concepts.md) · [Python API](docs/zh/api.md) · [开发指南](docs/zh/development.md) |
| **排查问题** | [常见问题](docs/zh/troubleshooting.md) |

## 🗂️ 项目结构

```text
src/worldaakit/
├── protocols/     契约定义
├── models/        模型插件，私有实现在 _backends/
├── benchmarks/    Benchmark 插件，私有实现在 _backends/
├── contracts/     Request、ArtifactBundle 等数据结构
└── _engine/       匹配、执行、缓存与结果记录
assets/            文档与 README 配图
docs/
├── en/            英文文档（benchmarks/、models/ 与框架指南）
└── zh/            中文文档（与 en/ 目录结构 1:1 镜像）
examples/          可直接运行的配置与脚本
scripts/           可选的平台兼容性辅助脚本（如 isaac51-rtx-compat/）
```

## 📄 许可

WorldAAKit 自有代码采用 [Apache License 2.0](LICENSE) 许可，发行包内包含按各自许可分发的第三方材料，完整来源、声明与许可证全文见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。模型权重、Benchmark 数据及外部源码遵循各自的许可。

<a id="citation"></a>

## ✒️ 引用

如果 WorldAA 或 WorldAAKit 对你的研究有所帮助，欢迎引用我们的[技术报告](https://arxiv.org/abs/2612.13258)：

```bibtex
@article{worldaa2026,
  title         = {WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis},
  author        = {Pan, Junshu and Zhou, Zhixiang and Hu, Xingyu and Wang, Wenhan and Bian, Kejia and Yuan, Xiaoyang and Zhao, Ji and Wang, Yuanshi and Liu, Zongkai and Hu, Ningxin and Yu, Tiancheng and Han, Tiancheng and Chen, Jiayin and Zhang, Kaipeng and Fu, Bin and Chen, Tianxing and Qiao, Yu and Zhang, Qiaosheng and Shao, Wenqi},
  journal       = {arXiv preprint arXiv:2612.13258},
  year          = {2026},
  eprint        = {2612.13258},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.13258}
}
```

## 🙏 致谢

我们衷心感谢 WorldAAKit 所集成的各开源 Benchmark、模型及评测工具的作者与贡献者。

---

<div align="center">
  <sub><a href="https://worldaa.sii.sh.cn/">WorldAA</a> · <a href="https://arxiv.org/abs/2612.13258">arXiv</a> · <a href="docs/zh/index.md">文档</a> · <a href="#worldaakit">回到顶部 ↑</a></sub>
</div>
