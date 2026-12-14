# WorldAAKit User & Developer Documentation

WorldAAKit is the open-source evaluation toolkit implementing [**WorldAA** (World Artificial Analysis)](https://worldaa.sii.sh.cn/), organizing evaluation across four task categories (T1–T4) and eight capability dimensions (C1–C8). You can [browse tasks and runbooks by T1–T4](benchmarks/README.md#browse-by-track). If this is your first time using WorldAAKit, start with a CPU-only mock evaluation. If you already have models, datasets, or API services ready, jump straight to the corresponding guide.

![Overview of the WorldAA cross-paradigm evaluation framework and WorldAAKit](../../assets/worldaa-overview.png)

| What I want to do | Start here |
|---|---|
| Install and complete a first scored run | [Installation](installation.md) → [Quickstart](quickstart.md) |
| Run a first GPU evaluation | [Cosmos 3 Edge × CV-Bench](first-evaluation.md), including a ready-to-run suite |
| Find data, environments, commands, and metrics for a benchmark | [Benchmark Guides](benchmarks/README.md) · [Task Taxonomy](benchmarks.md) |
| Choose registered models and endpoints | [Model & Benchmark Catalog](catalog.md) · [How Protocols Match](concepts.md) |
| Compare multiple models with a single config | [Suites & Configuration](configuration.md) · [Evaluation Workflow](workflow.md) |
| Call APIs or serve your own model | [Multimodal Chat APIs](understanding.md) · [Model Guides](models/README.md) · [Serving Models](serving.md) |
| Run robotics or interactive world models | [Robotics Evaluation](robotics.md) · [World-in-World](benchmarks/world-in-world.md) |
| Inspect scores, resume runs, or score only | [Outputs & Caching](results.md) · [Phased Evaluation](phased-evaluation.md) |
| Add new integrations | [Adding a Model](adding-a-model.md) · [Adding a Benchmark](adding-a-benchmark.md) · [Development & Docs](development.md) |
| Troubleshoot commands or environments | [CLI Reference](cli.md) · [Troubleshooting](troubleshooting.md) |

Commands are assumed to be run from the repository root. The suite `--test` flag applies each task's declared small-subset rule. Check the recorded results for actual coverage. For a single pair, use the benchmark's `limit` option.
