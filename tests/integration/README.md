# Integration tests

From the repository root, install the test dependencies with
`python -m pip install -e '.[test]'`. Run `python -m pytest` for the default
core, model, and benchmark tests.

## CPU

```sh
python -m pytest tests/integration/cpu -m integration -rs
```

Install the optional dependencies for the tests you want to run. The torchrun
and Pi05 RoboTwin tests need PyTorch (with Gloo for torchrun). PhyGround LoRA
merging needs PyTorch and `safetensors`. LingBot uses optional
model dependencies. Physics-IQ uses the `physics-iq` extra and FFmpeg/FFprobe
for media tests.

## GPU

```sh
WORLDAAKIT_RUN_GPU_TESTS=1 \
WORLDAAKIT_GPU_GEN_CONFIG=/path/to/generation.yaml \
WORLDAAKIT_GPU_ROBOT_CONFIG=/path/to/robotics.yaml \
python -m pytest tests/integration/gpu -m gpu -rs
```

Use CUDA-enabled PyTorch and prepare the checkpoints, data, and runtimes for
both suites. Each YAML selects one model and benchmark pair and sets
`benchmark.options.limit: 1`. Set the robotics adapter's episode count to one
(for example, `episodes: 1` for LIBERO) and select one task. The tests enable
suite test mode, write to each YAML's `output_dir`, and run fresh inference.
The generation suite stops after prediction. Use `WORLDAAKIT_REQUIRE_GPU=1`
in GPU CI to fail when CUDA or a selected smoke test's config is missing.

## External parity

```sh
WORLDAAKIT_TEST_VIDMAN_EVALUATOR=/path/to/VidMan/scripts/evaluate.py \
WORLDAAKIT_TEST_CALVIN_RESET=/path/to/calvin/calvin_models/calvin_agent/evaluation/utils.py \
python -m pytest tests/integration/external -m external -rs
```

Use the pinned sources in the [VidMan/CALVIN](../../docs/en/benchmarks/vidman-calvin.md)
guide. The CALVIN reset path can be omitted when the test can locate
`dependencies/calvin` next to the VidMan checkout.
