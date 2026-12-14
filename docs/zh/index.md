# WorldAAKit 使用与开发文档

WorldAAKit 是 [**WorldAA**（World Artificial Analysis）](https://worldaa.sii.sh.cn/)的开源评测工具包，围绕四大任务类别（T1–T4）与八个能力维度（C1–C8）组织跨范式评测。可按 [T1–T4 查找任务及运行手册](benchmarks/README.md#按任务查找)。首次使用可从 CPU 上的 mock 评测开始。已有模型、数据或 API 服务时，直接选择对应的指南。

![WorldAA 跨范式评测框架与 WorldAAKit 架构总览](../../assets/worldaa-overview.png)

| 我想做什么 | 从这里开始 |
|---|---|
| 安装并跑通一次评分 | [安装](installation.md) → [快速开始](quickstart.md) |
| 跑第一次 GPU 评测 | [Cosmos 3 Edge × CV-Bench](first-evaluation.md)，包含可直接使用的 suite |
| 找 benchmark 的数据、环境、命令与指标 | [Benchmark 指南](benchmarks/README.md) · [任务分类](benchmarks.md) |
| 选择已接入的模型与端点 | [模型与 benchmark 目录](catalog.md) · [契约如何匹配](concepts.md) |
| 用同一份配置比较多个模型 | [Suite 与配置](configuration.md) · [运行流程](workflow.md) |
| 调用 API 或将自己的模型部署为服务 | [多模态 Chat API](understanding.md) · [模型专项指南](models/README.md) · [部署模型](serving.md) |
| 运行机器人或交互式世界模型 | [机器人评测](robotics.md) · [World-in-World](benchmarks/world-in-world.md) |
| 查看分数、继续运行或只评分 | [结果与缓存](results.md) · [分阶段运行](phased-evaluation.md) |
| 添加新能力 | [接入模型](adding-a-model.md) · [接入 benchmark](adding-a-benchmark.md) · [开发与文档维护](development.md) |
| 排查命令或环境问题 | [CLI 参考](cli.md) · [常见问题](troubleshooting.md) |

命令默认在仓库根目录执行。suite 的 `--test` 使用各任务声明的小样本规则，实际覆盖范围以结果记录为准。单组合可使用 benchmark 的 `limit` 选项。
