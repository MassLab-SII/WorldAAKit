# WBench

**T3 交互式世界响应** · `wbench` · 多轮文本控制 I2V，每轮以上一段视频末帧继续生成，按原始轮次边界评分。

## 数据与环境

官方来源：[meituan-longcat/WBench](https://huggingface.co/datasets/meituan-longcat/WBench)。

```bash
hf download meituan-longcat/WBench --repo-type dataset \
  --local-dir "$WORLDAAKIT_DATA/wbench"
```

`data` 默认指向 `$WORLDAAKIT_DATA/wbench/`，保留 `cases/`、`images/`、`masks/`
及其相对路径。完整标注和 mask 仅供评分。
`full` 为 289 个 case，`navi` 为 158 个 case。

评分环境为 `worldaakit-wbench`，依赖按[固定上游版本](https://github.com/meituan-longcat/WBench/tree/8c8ab6743e97b851edfdcdebf43f8918bf302127)准备。
另需 `meituan-longcat/WBench-weights`、独立 PAVRM 环境与权重，以及同时支持 `image_url`、`video_url` 的 VLM 服务。

## 运行

在仓库根目录执行，先按[现成配置](../../../examples/wbench/wan2.2-5b.yaml)设置数据、权重、环境与裁判服务变量：

```bash
worldaakit suite setup --config examples/wbench/wan2.2-5b.yaml
worldaakit suite run --config examples/wbench/wan2.2-5b.yaml --preflight
```

示例使用 Wan2.2-TI2V-5B。完整协议包含 22 项指标、5 个维度。报告实际使用的裁判和指标范围。
