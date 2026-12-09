# Mock

Verify framework installation and result writing without data, weights, or GPUs. Run from `WorldAAKit/`:

```bash
worldaakit run --model mock --benchmark mock --output-dir outputs/mock --preflight
```

Inspect `scorecard.json` and `result.json` in the output directory; `exact_match` should be `1.0`.
