# WBench

**T3 Interactive World Response** · `wbench` · Multi-turn text-controlled I2V, continuing each turn from the final frame of the previous segment and scoring at original turn boundaries.

## Data and Environment

Official source: [meituan-longcat/WBench](https://huggingface.co/datasets/meituan-longcat/WBench).

```bash
hf download meituan-longcat/WBench --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/wbench"
```

`data` defaults to `$WORLDAAKIT_DATA/wbench/`, preserving `cases/`, `images/`, `masks/`, and their relative paths. Full annotations and masks are used for scoring only.
`full` contains 289 cases and `navi` contains 158 cases.

The scoring environment is `worldaakit-wbench`, with dependencies prepared per the [pinned upstream revision](https://github.com/meituan-longcat/WBench/tree/8c8ab6743e97b851edfdcdebf43f8918bf302127).
It also requires `meituan-longcat/WBench-weights`, a separate PAVRM environment and checkpoint, and a VLM service supporting both `image_url` and `video_url`.

## Running

Run from the repository root. First set the data, checkpoint, environment, and judge service variables per the [ready-to-use config](../../../examples/wbench/wan2.2-5b.yaml):

```bash
worldaakit suite setup --config examples/wbench/wan2.2-5b.yaml
worldaakit suite run --config examples/wbench/wan2.2-5b.yaml --preflight
```

The example uses Wan2.2-TI2V-5B. The complete protocol spans 22 metrics across 5 dimensions. Always report the actual judge used and metric scope.
