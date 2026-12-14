# DreamGen Bench

**T3 Interactive World Response** · `dreamgenbench` · Evaluates instruction following and physics alignment on EVAL-175.

## Data and Environment

Official source: [nvidia/EVAL-175](https://huggingface.co/datasets/nvidia/EVAL-175).

```bash
hf download nvidia/EVAL-175 --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/eval-175"
```

`data` defaults to `$WORLDAAKIT_DATA/eval-175/`. Keep the `gr1_object/`, `gr1_behavior/`, and `gr1_env/` directories along with their matched PNG/TXT pairs. The three currently public splits contain 126 samples in total.

Scoring uses `worldaakit-dreamgen`. The Qwen2.5-VL-7B and VideoCon-Physics judges run in separate environments due to differing Transformers version requirements.
See the [pinned GR00T-Dreams revision](https://github.com/NVIDIA/GR00T-Dreams/tree/ec3881d44545016871997f8e17dd15f1d792e91d) for dependencies and the native scoring workflow.
Place model and judge weights under `worldaakit_models/`.

## Running

Run from the repository root. First set the data, checkpoint, GPU, and environment variables per the [ready-to-use config](../../../examples/dreamgenbench/wan2.2-5b.yaml):

```bash
worldaakit suite setup --config examples/dreamgenbench/wan2.2-5b.yaml
worldaakit suite run --config examples/dreamgenbench/wan2.2-5b.yaml --preflight
```

The example uses Wan2.2-TI2V-5B I2V. The physics alignment mean is reported only when both Physics Alignment I and II complete, and results are aggregated per split.
