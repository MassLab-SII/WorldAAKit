# Installation & Environment Selection

## Choose by Use Case

WorldAAKit requires Python 3.10 or later. The base installation includes `jsonschema`, `PyYAML`, `python-dotenv`, `huggingface-hub`, PyAV, and Pillow, as well as pandas, PyArrow, NumPy, OpenCV (headless), NetworkX, Matplotlib, and Requests for QA data preparation and scoring.
Dependencies for local models are provided via extras or isolated environments, depending on your use case:

| Use Case | Installation | GPU |
|---|---|---|
| Trial, mock runs, config validation | Core environment: `pip install -e .` | Not required |
| API model evaluation | Core environment: `pip install -e .`, plus the integration's extra if needed (e.g., `[stevo]`) | Not required |
| Local Hugging Face models & judges | Core environment: `pip install -e '.[hf]'` | CUDA required |
| Models, judges, scorers, or simulators with conflicting dependencies | Core environment plus [isolated environments](environments.md) | Depends on integration |

Without a GPU, benchmarks that support an API judge can switch to `openai-chat`.
The scorer identity changes accordingly, so the scores are not directly comparable to official results.

## Install the Core Environment

Clone the repository and enter its root directory:

```bash
git clone https://github.com/MassLab-SII/WorldAAKit.git
cd WorldAAKit
```

Create the core environment `worldaakit-core` and install the package in editable mode:

```bash
conda create -n worldaakit-core -c conda-forge python=3.10 pip 'ffmpeg=*=gpl_*'
conda activate worldaakit-core
python -m pip install -e .
```

The standard conda environment includes `ffmpeg`, `ffprobe`, and the CPU H.264 encoder `libx264`, with no GPU required. You do not need to recreate an existing core environment. If these tools are missing, run `conda install -n worldaakit-core -c conda-forge 'ffmpeg=*=gpl_*'`. Running `pip install -e .` alone installs the framework into any existing Python ≥3.10 environment, but does not install those two CLI tools.

### Local Hugging Face Models

```bash
python -m pip install -e '.[hf]'
```

The `hf` extra provides the standard Hugging Face stack (Torch, Diffusers, Transformers, etc.) with minimum version bounds only: Transformers 4.57+ is required for Qwen3-VL.
On Linux, the default Torch wheel bundles a CUDA runtime. If your driver does not support it, install a matching version from the official PyTorch index first, then install `hf`—the already installed Torch will be preserved:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # replace cu124 to match your driver
python -m pip install -e '.[hf]'
```

When running built-in vLLM judges on Linux with NVIDIA GPUs, install the `vllm` extra as needed. Running judges alone does not require `hf`. If the same environment also runs Diffusers or other generative models, install `.[hf,vllm]` together.

```bash
python -m pip install --dry-run -e '.[vllm]'
# Verify it will not overwrite Torch / Transformers versions required by other models before installing
python -m pip install -e '.[vllm]'
python -m pip check
```

vLLM's prebuilt extensions are tied to specific PyTorch and CUDA builds. If it conflicts with a stack you must keep, point only the judge's `environment` to a compatible isolated environment rather than force-upgrading the core environment.
For models that require newer Diffusers pipelines (such as Cosmos3 or MiniMax-H3), see [Image & Video Generation](generation.md#generative-models).

## Verify Installation

```bash
python -c 'import sys, worldaakit; print(sys.executable); print(worldaakit.__version__)'
python -m worldaakit plan --model mock --benchmark mock
python -m worldaakit run --model mock --benchmark mock --output-dir outputs/install-check
```

The final command should succeed with metric `exact_match: 1.0`. See [Quickstart](quickstart.md) for how to read the results.
`python -m worldaakit` and `worldaakit` share the same entry point, and the module form helps confirm which interpreter is running.
For real model-benchmark pairs, use `worldaakit doctor --model ID --benchmark ID` or `worldaakit suite doctor --config X` to check dependencies and assets.

## Isolated Environments

Components such as the VILA judge, the official Wan backend, and Physics-IQ scoring conflict with core environment dependencies and use isolated environments declared by their plugins.
See [Model & Scoring Environments](environments.md) for environment boundaries, the `environment` option, and per-environment installation commands.
Specifying an environment name does not automatically create it or install dependencies: `setup` can create environments via `environment_file`, whereas `run` never installs missing inference packages.

## Optional Dependencies

Install extras with `python -m pip install -e '.[name]'`, separating multiple extras with commas:

| Extra | Purpose |
|---|---|
| `hf` | Local Hugging Face models and judges: Torch, Diffusers, Transformers, etc. |
| `vllm` | Local vLLM judges such as `phyjudge-9b` for PhyGround (not enabled in base install) |
| `stevo` | StEvo task preparation |
| `physics-iq` | Physics-IQ scoring dependencies (use the conda-forge environment from the environment guide when H.264 encoding is needed) |
| `wan` | Built-in official Wan backend, installed in an isolated environment (also requires a compatible FlashAttention build) |
| `dev` | Ruff linter |
| `test` | Pytest, pytest-xdist, and packaging test tools |
| `docs` | MkDocs Material documentation site |

GPU, CUDA, and simulator prerequisites vary by model and benchmark; see the individual guides for hardware requirements.

## Data, Checkpoints, and API Keys

```bash
worldaakit paths data
worldaakit paths models
```

When launched from the project root, datasets default to `worldaakit_data/` and model/judge weights default to `worldaakit_models/`. To use shared storage persistently, copy `.env.example` to `.env` and set both variables to your actual directories.
See [Data Preparation](benchmarks/README.md) for data sources and exact directory layouts.

The CLI automatically loads `.env` from the **current working directory at launch**, with existing shell environment variables taking precedence. To specify a different file, place the global flag before the subcommand:

```bash
worldaakit --env-file /secure/worldaakit.env catalog list
```

Write `api_key_env: YOUR_KEY_VARIABLE` in configuration files and keep the secret value in environment variables. See [Seedance](models/seedance25.md) and [Visual Understanding](understanding.md) for API configuration examples.

Once installed, continue to [Quickstart](quickstart.md) or [First Real Evaluation](first-evaluation.md).
