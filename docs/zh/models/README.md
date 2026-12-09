# 模型专项指南

WorldAAKit 内置的完整模型列表、协议端点与默认路径请参见 [内置模型与 Benchmark 目录](../catalog.md)，本地模型的通用部署与依赖隔离请参见 [模型与评分环境](../environments.md) 和 [远程模型服务](../serving.md)。

本目录（`docs/{en,zh}/models/`）专门存放**具有特殊鉴权、异步任务回执、网关协议或额外前置流程**的模型专项文档，每个模型独立维护、相互解耦：

| 模型 | 模型 ID | 适用协议 | 专项说明 |
|---|---|---|---|
| [Seedance 2.5 API](seedance25.md) | `seedance2.5` | `generation.text_to_video`、`generation.image_text_to_video` | 火山方舟 / `/v1` 兼容网关鉴权、首帧尺寸适配、限速并发、异步回执续跑与内容审核排除策略 |
| [LingBot-World 2.0](lingbot-world-v2.md) | `lingbot-world-v2-14b-causal-pretrain`、`lingbot-world-v2-causal-fast` | `generation.image_text_to_video`、`generation.camera_to_video` | 上游 `robbyant/lingbot-world-v2` 仓库拉取（`options.repo`）、Conda 环境、共享权重与 CC BY-NC-SA 4.0 许可说明 |

如需接入新的模型适配器，请参见 [接入模型](../adding-a-model.md)。若新模型具备特殊的外部服务协议、异步轮询或权重准备流程，可在 `docs/{en,zh}/models/<model-id>.md` 新增独立说明并在本页登记。
