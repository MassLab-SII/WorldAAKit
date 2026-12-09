# Model Guides

For the complete list of built-in WorldAAKit models, protocol endpoints, and default paths, see the [Built-in Catalog](../catalog.md). For general deployment and dependency isolation of local models, see [Model & Judge Environments](../environments.md) and [Remote Model Serving](../serving.md).

This directory (`docs/{en,zh}/models/`) hosts dedicated guides for models with **special authentication, asynchronous task receipts, gateway protocols, or extra prerequisite workflows**, maintained independently and decoupled from one another:

| Model | Model ID | Supported Protocols | Dedicated Guide Covers |
|---|---|---|---|
| [Seedance 2.5 API](seedance25.md) | `seedance2.5` | `generation.text_to_video`, `generation.image_text_to_video` | Volcengine Ark / `/v1`-compatible gateway auth, first-frame resizing, concurrency & rate limiting, async receipt resume, and content-moderation exclusion policy |
| [LingBot-World 2.0](lingbot-world-v2.md) | `lingbot-world-v2-14b-causal-pretrain`, `lingbot-world-v2-causal-fast` | `generation.image_text_to_video`, `generation.camera_to_video` | Upstream `robbyant/lingbot-world-v2` checkout (`options.repo`), Conda environment, shared assets, and CC BY-NC-SA 4.0 terms |

To integrate a new model adapter, see [Adding a Model](../adding-a-model.md). If a new model introduces specialized external service protocols, asynchronous polling, or checkpoint preparation workflows, add a standalone guide at `docs/{en,zh}/models/<model-id>.md` and register it on this page.
