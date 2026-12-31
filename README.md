<div align="center">

# WorldAAKit

[![WorldAA Leaderboard](https://img.shields.io/badge/WorldAA-Leaderboard-0D9488?style=flat-square)](https://worldaa.sii.sh.cn/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13258-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.13258)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-2563EB?style=flat-square)](LICENSE)

**🌐 English** | [简体中文](README_zh-CN.md)

[🚀 Quickstart](#quickstart) · [🧭 Tracks](#tracks) · [🔌 Protocols](#protocols) · [📋 Catalog](docs/en/catalog.md) · [🧪 Examples](examples/README.md) · [📖 Documentation](docs/en/index.md) · [✒️ Citation](#citation)

</div>

---

**WorldAAKit** is the open-source evaluation toolkit implementing [**WorldAA** (World Artificial Analysis)](https://worldaa.sii.sh.cn/) — a unified framework characterizing world modeling capabilities across **four task categories (T1–T4)**, **eight capability dimensions (C1–C8)**, and **five model paradigms** (`VLM`, `Video`, `GWM`, `WAM`, and `VLA`). Models and benchmarks each declare the protocols they support, while the framework verifies compatibility before execution, orchestrates isolated runtimes, supports per-sample resume, and records hash-verified, traceable evidence.

<table>
  <tr>
    <th width="50%">WorldAAKit architecture (5:39)</th>
    <th width="50%">Model integration and evaluation (6:30)</th>
  </tr>
  <tr>
  <td>

https://github.com/user-attachments/assets/2f9cc0a7-8685-43c8-92af-4fe62b871e78

  </td>
  <td>

https://github.com/user-attachments/assets/d695a89c-c5c3-48f8-a258-288bd8bd0404

  </td>
  </tr>
</table>

<p align="center">
  <img src="assets/worldaa-overview.png" alt="Overview of the WorldAA cross-paradigm evaluation framework and WorldAAKit" width="100%" />
  <br />
  <sub><em>Overview of the WorldAA cross-paradigm evaluation framework (T1–T4, C1–C8) and the WorldAAKit execution core.</em></sub>
</p>

## ✨ Key Features

- 🎯 **One interface across four evaluation tracks.** Visual understanding, media generation, interactive world response, and closed-loop robotics control share the same declaration and invocation model.
- 🧩 **Decoupled, protocol-driven integration.** Models and benchmarks integrate independently in their own adapters. Adding a new protocol requires no changes to matching or execution logic, and existing integrations continue working untouched.
- 🏛️ **Official evaluation semantics preserved.** Benchmarks can reuse official simulators, evaluators, and judges inside their own backends and isolated Python environments; any open-weight or alternative judge route is marked explicitly in the benchmark's guide and result metadata.
- 🔁 **Traceable and resumable runs.** Every run saves per-sample predictions, scoring evidence, and provenance metadata. Interrupted runs resume automatically by reusing valid predictions per sample ID.

## ⚙️ How It Works

<p align="center">
  <img src="assets/worldaakit-architecture.png" alt="Architecture of WorldAAKit: Benchmark Plugin, WorldAAKit Core, Model Plugin, and Run Record" width="92%" />
  <br />
  <sub><em>WorldAAKit architecture: shared protocols connect independent benchmark and model plugins through a unified core.</em></sub>
</p>

- **Offline evaluation** invokes `predict` per sample (e.g., CV-Bench sends images and questions to the model and computes accuracy against ground truth).
- **Closed-loop evaluation** drives a simulator via the benchmark's `rollout`. The simulator emits observations and the model returns actions until episode termination, using the exact same invocation interface.
- **Independent integration** relies solely on shared [protocols](#protocols). If a model implements at least one protocol accepted by a benchmark, the combination can be evaluated. For example, `pi05` implements protocols for LIBERO, RoboTwin, and RoboDojo, while `robodojo` accepts both robotics policies and tool-calling chat models.
- **Judges belong to the benchmark.** Benchmarks requiring a judge load or call it inside their own backend, while the framework only hands model outputs to the benchmark.

<a id="tracks"></a>

## 🧭 Supported Evaluation Tracks

WorldAA organizes evaluation across **four task categories (T1–T4)** and **eight capability dimensions (C1–C8)**: Visual Quality, Setting & Control Adherence, World State Representation, Temporal Dynamics, Physical Reasoning & Plausibility, Causal & Counterfactual Reasoning, World State Consistency, and Goal Achievement & Downstream Utility (see [Task & Capability Taxonomy](docs/en/benchmarks.md)).

| WorldAA Task Category | Core Question | Representative Benchmarks |
|---|---|---|
| **T1** World Understanding | What is the world like? | [Video-MME-v2](docs/en/benchmarks/video-mme-v2.md), [CV-Bench](docs/en/benchmarks/cv-bench.md), [VSI-Bench](docs/en/benchmarks/vsi-bench.md), [PhysBench](docs/en/benchmarks/physbench.md) |
| **T2** World Generation & Prediction | How might the world evolve? | [VBench 2.0](docs/en/benchmarks/vbench2.md), [WorldModelBench](docs/en/benchmarks/worldmodelbench.md), [PhyGround](docs/en/benchmarks/phyground.md), [Physics-IQ](docs/en/benchmarks/physics-iq.md) |
| **T3** Interactive World Response | How does the world change in response to a given intervention? | [StEvo-Bench](docs/en/benchmarks/stevo.md), [WBench](docs/en/benchmarks/wbench.md), [RBench](docs/en/benchmarks/rbench.md), [World-in-World](docs/en/benchmarks/world-in-world.md) |
| **T4** Action, Planning & Utility | How should an agent act to achieve a goal? | [RoboDojo](docs/en/benchmarks/robodojo.md), [RoboTwin 2.0](docs/en/benchmarks/robotwin2.md), [LIBERO](docs/en/benchmarks/libero.md) |

> [!NOTE]
> Track classification depends on the benchmark's evaluation objective rather than the model type. The same image-to-video model can predict physical evolution in PhyGround (**T2**) and generate action-conditioned outcomes in RBench (**T3**).

See the [Built-in Catalog](docs/en/catalog.md) for all models and benchmarks, and the [Benchmarks Handbook](docs/en/benchmarks/README.md#browse-by-track) for data preparation and run commands.

<a id="quickstart"></a>

## 🚀 Quickstart

### 1. Install & Self-Check

Requires **Python 3.10+**. Run from the repository root (no GPU required):

```bash
git clone https://github.com/MassLab-SII/WorldAAKit.git
cd WorldAAKit
python -m pip install -e .
```

```bash
worldaakit run --model mock --benchmark mock --output-dir outputs/quickstart
```

The terminal reports `exact_match: 1.0` and prints the output directory. See [Installation](docs/en/installation.md) and the [CPU Quickstart](docs/en/quickstart.md) for details.

### 2. Inspect Compatible Combinations

List compatible models and matched protocols for every benchmark, or dry-run a specific pair before loading any weights:

```bash
worldaakit catalog matrix
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
```

`plan` checks protocol compatibility and prerequisites without starting any model, returning `runnable`, `needs_setup`, `blocked`, or `not_applicable` with actionable details (see [CLI Reference](docs/en/cli.md)).

### 3. Configure Data & Model Directories

```bash
cp -n .env.example .env
```

```dotenv
WORLDAAKIT_DATA=/path/to/worldaakit_data
WORLDAAKIT_MODELS=/path/to/worldaakit_models
```

Absolute paths are recommended. `worldaakit` automatically loads `.env` from the current directory (see [Configuration](docs/en/configuration.md#paths-and-variable-expansion)).

### 4. First Real Evaluation: Cosmos 3 Edge × CV-Bench

The example splits all 2,638 CV-Bench questions across eight NVIDIA GPUs, with one model replica per GPU. For a single GPU, set `gpus: [0]` in the YAML. Follow the [CV-Bench Handbook](docs/en/benchmarks/cv-bench.md) to prepare the environment, data, and weights, then run the [example config](examples/cv-bench/cosmos3-edge.yaml):

```bash
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

Inspect `official_combined_accuracy` in the cell's `result.json`. Add `--test` to the command above for a small subset. See [Example Configs](examples/README.md) for more combinations.

### 💡 Common Workflows

| Goal | Approach |
|---|---|
| **Call deployed models or commercial APIs** | Serve local models via `worldaakit serve`, or connect to remote APIs via model plugins. [Remote Serving](docs/en/serving.md) · [Multimodal Chat APIs](docs/en/understanding.md) · [Model Guides](docs/en/models/README.md) |
| **Split generation and scoring across machines** | Run with `--skip-score` on the first machine, copy the run directory to the scoring machine, and score with `--score-from DIR`. [Phased Evaluation](docs/en/phased-evaluation.md) |
| **Resume after interruption** | Re-run with the same `output_dir` to reuse valid predictions per sample ID. Use a new output directory when changing prompts or parameters. [Outputs & Resume](docs/en/results.md) |
| **Compare checkpoints of the same architecture** | Keep the same model ID, pass `checkpoint`, and distinguish runs with `--display-name`. |

<a id="protocols"></a>

## 🔌 Protocols

A protocol (`Protocol` in code) is the complete specification of an invocation between a model and a benchmark — inputs, outputs, and execution semantics. It is the only contract shared between both sides.

| Concept | Definition | Example |
|---|---|---|
| **Protocol** | Globally unique specification of an invocation | `generation.text_to_video` |
| **Model** | An ID plus the protocols it implements, with weights passed as options | `pi05` with `checkpoint` |
| **Benchmark** | An ID plus accepted protocols, data, workflow, and scoring | `robodojo` |

> [!IMPORTANT]
> **One rule governs matching:** if a model implements a protocol accepted by a benchmark together with all required capability flags, the combination can be evaluated. The framework does not branch on model or benchmark IDs, does not maintain pairwise compatibility tables, and does not silently convert between protocols.

### 📦 Built-in Protocols

| Prefix | Role | Protocols |
|---|---|---|
| `chat` | Multimodal conversation, text answers, and tool calling | `chat` |
| `generation.` | Image or video generation | `text_to_image`, `text_to_video`, `image_text_to_video`, `image_text_to_image`, `video_text_to_video`, `video_text_reference_to_video`, `camera_to_video`, `action_to_video`, `worldolympiad.chunked_rollout` |
| `robot.<env>.` | Action output inside a robotics environment | `libero.osc_pose`, `libero.osc_pose_joints`, `robotwin.joint`, `robotwin.eef`, `robodojo.joint`, `robodojo.eef`, `calvin.rel_eef`, `calvin.feedback` |
| `service.` | External service accessed directly by an official harness | `openai_chat_completions` |

Prefixes are for grouping only; matching compares full protocol names. Definitions live in [`src/worldaakit/protocols/`](src/worldaakit/protocols/).

### 📝 Declaring Protocols

Models and benchmarks declare `protocol` (single) or `protocols` (multiple):

```python
from worldaakit.adapter import ModelAdapter
from worldaakit.protocols import DEMO_ECHO


class MockModel(ModelAdapter):
    id = "mock"
    protocol = DEMO_ECHO

    def predict(self, request):
        return {"answer": str(request.inputs["prompt"].data)}
```

A benchmark accepting multiple protocols (`robodojo`):

```python
from worldaakit.protocols import CHAT, ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT

protocols = (
    ROBOT_ROBODOJO_JOINT,
    ROBOT_ROBODOJO_EEF,
    CHAT.flags("image", "multi_image", "interleaved", "multi_turn", "tools", "usage"),
)
```

Constant names mirror protocol names (`robot.robodojo.joint` → `ROBOT_ROBODOJO_JOINT`). When multiple protocols match, select one with `--protocol`. See [Core Concepts](docs/en/concepts.md) for full details.

## 🧩 Integrating Your Own Model or Benchmark

| Target | What to Do |
|---|---|
| **New Model** | Declare protocols in `src/worldaakit/models/`, implement `predict(request)`, and return contract-compliant outputs. [Adding a Model](docs/en/adding-a-model.md) |
| **New Benchmark** | Declare accepted protocols in `src/worldaakit/benchmarks/`, implement `cases()` and `evaluate()` (plus `turns()` or `rollout()` for interactive tasks). [Adding a Benchmark](docs/en/adding-a-benchmark.md) |
| **New Protocol** | Add a definition under `src/worldaakit/protocols/` without modifying matching or execution code. |

Generate plugin scaffolds with the CLI:

```bash
worldaakit new model my-model
worldaakit new benchmark my-benchmark
```

In-repo plugins are auto-discovered, and external plugins register via Python entry points.

## 📚 Documentation

| Topic | Links |
|---|---|
| **Getting Started** | [Installation](docs/en/installation.md) · [CPU Quickstart](docs/en/quickstart.md) · [First Real Evaluation](docs/en/first-evaluation.md) · [Environments](docs/en/environments.md) |
| **User Guide** | [Workflow](docs/en/workflow.md) · [Suites & Configuration](docs/en/configuration.md) · [CLI Reference](docs/en/cli.md) · [Outputs & Resume](docs/en/results.md) |
| **Tracks, Models & Benchmarks** | [World Understanding](docs/en/understanding.md) · [Generation](docs/en/generation.md) · [Robotics](docs/en/robotics.md) · [Model Guides](docs/en/models/README.md) · [Benchmarks Handbook](docs/en/benchmarks/README.md) |
| **Developer Guide** | [Core Concepts](docs/en/concepts.md) · [Python API](docs/en/api.md) · [Development & Docs](docs/en/development.md) |
| **Troubleshooting** | [Troubleshooting](docs/en/troubleshooting.md) |

## 🗂️ Repository Structure

```text
src/worldaakit/
├── protocols/     Protocol definitions
├── models/        Model plugins (private backends in _backends/)
├── benchmarks/    Benchmark plugins (private backends in _backends/)
├── contracts/     Request, ArtifactBundle, and core data structures
└── _engine/       Matching, execution, caching, and result recording
assets/            Documentation and README figures
docs/
├── en/            English documentation (benchmarks/, models/, guides)
└── zh/            Chinese documentation (1:1 mirror of en/)
examples/          Ready-to-run suite configs and scripts
scripts/           Optional platform compatibility helpers (e.g. isaac51-rtx-compat/)
```

## 📄 License

WorldAAKit-authored code is licensed under the [Apache License 2.0](LICENSE). Distributions include third-party components under their respective licenses, documented in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). Model weights, benchmark datasets, and externally prepared upstream code follow their own licenses.

<a id="citation"></a>

## ✒️ Citation

If you find WorldAA or WorldAAKit useful in your research, please consider citing our [technical report](https://arxiv.org/abs/2612.13258):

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

## 🙏 Acknowledgements

We sincerely thank all authors, maintainers, and contributors of the open-source benchmarks, models, and evaluation tools integrated in WorldAAKit.

---

<div align="center">
  <sub><a href="https://worldaa.sii.sh.cn/">WorldAA</a> · <a href="https://arxiv.org/abs/2612.13258">arXiv</a> · <a href="docs/en/index.md">Documentation</a> · <a href="#worldaakit">Back to top ↑</a></sub>
</div>
