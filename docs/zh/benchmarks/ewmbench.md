# EWMBench

**T3 交互式世界响应** · `ewmbench` · 首帧与指令生成机器人操作视频，评测多样性、场景一致性、轨迹一致性与语义。

## 数据与环境

官方来源：[agibot-world/EWMBench](https://huggingface.co/datasets/agibot-world/EWMBench)。

```bash
hf download agibot-world/EWMBench gt_dataset.tar \
  --repo-type dataset --local-dir "$WORLDAAKIT_DATA/ewmbench"
tar -xf "$WORLDAAKIT_DATA/ewmbench/gt_dataset.tar" -C "$WORLDAAKIT_DATA/ewmbench"
```

解压后，`data` 默认指向
`$WORLDAAKIT_DATA/ewmbench/gt_dataset/`，每个 `<task>/<episode>/` 下保留
`prompt/introduction.txt`、`prompt/init_frame.png` 和 `video/`。
完整数据为 21 个 episode，默认各生成 3 次，共 63 条视频。

评分使用 `worldaakit-ewmbench`，按[固定上游版本](https://github.com/AgibotTech/EWMBench/tree/3a5531c0e6b6be51431251ed5617b9e48c852098)准备依赖，另需 FFmpeg。
权重包括 EWMBench 的 DINOv2、YOLO-World、CLIP B/32、CLIP B/16 与 Qwen2.5-VL-7B caption 裁判，均放入 `worldaakit_models/`。

## 运行

在仓库根目录执行，先按[现成配置](../../../examples/ewmbench/wan2.2-5b.yaml)设置数据、模型、评分权重与环境变量：

```bash
worldaakit suite setup --config examples/ewmbench/wan2.2-5b.yaml
worldaakit suite run --config examples/ewmbench/wan2.2-5b.yaml --preflight
```

生成模型为 Wan2.2-TI2V-5B，评分与 caption 裁判使用独立环境。结果分别报告四类指标。

`semantics.logic_constraints` 表示裁判判定满足逻辑约束的试验占比。每次参与评分的试验都需要一个 `Overall_Constraints` 判定。评分器接受布尔值、0 或 1 及对应的字符串。判定缺失或无法识别时，评分会停止。复用缓存时，评分器会根据保存的原始判定重新计算该指标，无需再次调用裁判模型。
