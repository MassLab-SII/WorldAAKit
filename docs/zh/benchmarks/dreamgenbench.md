# DreamGen Bench

**T3 交互式世界响应** · `dreamgenbench` · EVAL-175 上的指令遵循与物理一致性评测。

## 数据与环境

官方来源：[nvidia/EVAL-175](https://huggingface.co/datasets/nvidia/EVAL-175)。

```bash
hf download nvidia/EVAL-175 --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/eval-175"
```

`data` 默认指向 `$WORLDAAKIT_DATA/eval-175/`。保留 `gr1_object/`、`gr1_behavior/`、
`gr1_env/` 三个目录及其中同名配对的 PNG/TXT 文件。当前三个公开 split 共 126 条。

评分使用 `worldaakit-dreamgen`。Qwen2.5-VL-7B 与 VideoCon-Physics 裁判因 Transformers 版本不同，分别使用独立环境。
依赖与原生评分流程见[固定 GR00T-Dreams 版本](https://github.com/NVIDIA/GR00T-Dreams/tree/ec3881d44545016871997f8e17dd15f1d792e91d)。
模型与裁判权重统一放入 `worldaakit_models/`。

## 运行

在仓库根目录执行，先按[现成配置](../../../examples/dreamgenbench/wan2.2-5b.yaml)设置数据、checkpoint、GPU 与环境变量：

```bash
worldaakit suite setup --config examples/dreamgenbench/wan2.2-5b.yaml
worldaakit suite run --config examples/dreamgenbench/wan2.2-5b.yaml --preflight
```

示例使用 Wan2.2-TI2V-5B I2V。只有 Physics Alignment I、II 都完成时才报告物理一致性均值。结果按 split 分开汇总。
