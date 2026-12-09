# Mock

验证框架安装与结果写入，无需数据、权重或 GPU。在 `WorldAAKit/` 执行：

```bash
worldaakit run --model mock --benchmark mock --output-dir outputs/mock --preflight
```

检查输出目录中的 `scorecard.json` 和 `result.json`，其中 `exact_match` 应为 `1.0`。
