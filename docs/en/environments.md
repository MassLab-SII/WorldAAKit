# Model & Judge Environments

WorldAAKit keeps evaluation to a single command for users without stuffing conflicting dependencies into one environment. The primary environment, `worldaakit-core`, runs the framework and standard Hugging Face models (see the [Installation Guide](installation.md)). Models, judges, and scoring programs with conflicting dependency stacks run in isolated environments invoked by the framework in separate workers:

| Environment | Purpose |
|---|---|
| `worldaakit-core` | Framework and FFmpeg, plus optional `hf` (Wan2.2 Diffusers, MiniMax-H3, and standard Hugging Face models) and `vllm` (PhyGround's `phyjudge-9b`) |
| `worldaakit-worldmodelbench` | Judge `vila-ewm-qwen2-1.5b` (WorldModelBench) |
| `worldaakit-wan` | Wan official backend `wan2.2-*-official` |
| `worldaakit-physics-iq` | Physics-IQ scoring |

Environments for robotics, simulation, and other integrations are documented in their respective [Benchmark Handbooks](benchmarks/README.md) and [Robotics Evaluation](robotics.md).

## Default Environments and Overrides

Models inheriting from generic base classes (`MediaModel`, `LocalChatModel`, `VllmChat`) use the primary environment by default. A concrete adapter overrides `environment` in `runtime` only when its official stack has conflicts. Judges belong to their benchmark's backend and declare their own runtime environment. Models that share the primary environment with the framework are still loaded in isolated workers, with GPU assignment and sharding handled by the framework.

Users can override the environment of any model, benchmark, or benchmark judge via the `environment` option, which accepts a conda environment name (`habitat025`), an environment directory (`/envs/habitat025`), or an absolute interpreter path (`/envs/habitat025/bin/python`):

```yaml
models:
  - id: wan2.2-ti2v-5b
    options:
      environment: your-model-env
      gpus: [0]
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options:
          environment: your-judge-env
          gpus: [1]
```

| Executed Component | Environment Requirements |
|---|---|
| WorldAAKit, adapters, or framework workers | Python ≥3.10 with this repository installed |
| Standalone official harnesses, such as [World-in-World](benchmarks/world-in-world.md) | Prepared per official instructions (Python 3.9 is supported and this repository does not need to be installed) |

Isolated environments that execute adapters must also have this repository installed: from the repository root, run `python -m pip install -e .` with that environment's Python. This installs only the framework's core dependencies, and worker preflight checks explicitly report any missing packages or adapters. The environment is not part of cache matching, so switching environments does not invalidate existing results. For how to write standalone official harnesses, see [Adding a Benchmark](adding-a-benchmark.md#isolated-environments-for-official-harnesses).

Self-hosted persistent services (such as vLLM or SAM2) only need their endpoint URL specified in YAML, whereas built-in vLLM judges are launched by the framework within their configured environment. Existing equivalent environments do not need to be renamed: set `environment` in your suite config, or override the corresponding `*_ENV` variables in launch scripts. In example scripts, Hugging Face model and judge environments default to `WORLDAAKIT_CORE_ENV`.

## VILA

WorldModelBench's VILA-EWM judge uses the isolated environment `worldaakit-worldmodelbench`, which depends on `torch==2.3.0` and `transformers==4.46.0`. For installation from scratch, upstream commit selection, and GPU verification commands, see the [WorldModelBench Judge Environment](benchmarks/worldmodelbench.md#environment).

## PhyGround

Scoring code is built in. By default, PhyJudge preprocesses videos with FFmpeg and runs inference with vLLM in the primary environment. Configure a separate judge environment only when the GPU software stack conflicts—see the [PhyGround Environment](benchmarks/phyground.md#environment).

## Wan Official Backend

`wan2.2-ti2v-5b` uses a Diffusers checkpoint in the primary environment by default, explicitly selecting `WanPipeline` or `WanImageToVideoPipeline` per endpoint without being constrained by the official `wan` package's `transformers<=4.51.3` requirement. When strict reproduction of the official `generate.py`, FSDP, or Ulysses is needed, switch to `wan2.2-ti2v-5b-official` or `wan2.2-i2v-a14b-official`.

The official backend bundles the TI2V-5B and I2V-A14B generation code pinned to `Wan-Video/Wan2.2@42bf4cfaa384bc21833865abc2f9e6c0e67233dc`. There is no need to clone the upstream source or set `repo`—simply prepare an official-format checkpoint and an isolated environment:

```bash
conda create -n worldaakit-wan python=3.10 -y
conda run -n worldaakit-wan pip install -e '.[wan]'
# Required: install a FlashAttention 2 or 3 build compatible with your server's CUDA, Torch, and Python versions.
# Example building FlashAttention 2 from source (requires the CUDA toolkit):
conda run -n worldaakit-wan pip install flash-attn --no-build-isolation
```

The `wan` extra includes inference dependencies for these two models only and excludes other Wan tasks or prompt-expansion services. Running the official backend requires CUDA and FlashAttention.

## Physics-IQ

Both the Verified and Original Physics-IQ scorers and the two official description CSVs are built in. Simply place the GT videos and switch frames under `$WORLDAAKIT_DATA/physics-iq/`—no evaluator repository checkout is required:

```bash
conda create -n worldaakit-physics-iq -c conda-forge --override-channels \
  python=3.10 opencv ffmpeg 'pandas>=2' 'numpy>=1.23.5' joblib pillow tqdm -y
conda run -n worldaakit-physics-iq pip install -e .
```

`ffmpeg` and `ffprobe` must be available on `PATH` inside the scoring environment. Scoring does not require Torch, GPUs, or plotting libraries. Set the benchmark's `environment` option to this environment name or the absolute path to an existing environment.

The scorer uses OpenCV's `avc1` `VideoWriter` to save frame-interpolated reference videos, so it must be able to encode H.264 in addition to decoding it. Some PyPI `opencv-python[-headless]` wheels ship without a working H.264 encoder. The environment above prepares OpenCV and FFmpeg from the same `conda-forge` stack and does not overwrite OpenCV via a pip extra. For an existing environment, run a quick encoding check first:

```bash
conda run -n worldaakit-physics-iq python -c 'import cv2, tempfile; from pathlib import Path; d=tempfile.TemporaryDirectory(); w=cv2.VideoWriter(str(Path(d.name)/"probe.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 16, (32,32)); ok=w.isOpened(); w.release(); d.cleanup(); assert ok, "OpenCV avc1/H.264 encoder unavailable"'
```

On nodes with limited CPU quotas, set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid thread contention. Scoring parallelism is controlled separately via the benchmark's `n_process` option.
