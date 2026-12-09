# vlabench-static

Prepare data following the [vlabench-static Handbook](../../docs/en/benchmarks/vlabench-static.md) ([中文手册](../../docs/zh/benchmarks/vlabench-static.md)). Install WorldAAKit in the control and model environments, and set `QA_CHECKPOINT`, `QA_ENV`, and `WORLDAAKIT_DATA`.

Run with the standard `worldaakit` CLI:

```bash
# Quick smoke check (--test)
worldaakit suite plan --config examples/vlabench-static/edge.yaml --test
worldaakit suite run  --config examples/vlabench-static/edge.yaml --test

# Full split
worldaakit suite run  --config examples/vlabench-static/edge.yaml
```

For proportional subset evaluation (`0 < sample_ratio <= 1`), set `sample_ratio` / `sample_seed` / `selection` under `benchmark.options` in the YAML or pass `--benchmark-option sample_ratio=0.1 --benchmark-option sample_seed=2024` via `worldaakit run`. See [Visual Understanding & QA](../../docs/en/understanding.md#unified-proportional-subsets) ([中文说明](../../docs/zh/understanding.md#统一比例子集)).
