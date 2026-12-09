# WorldOlympiad

**T3 交互式世界响应** · `worldolympiad` · 分段提示词驱动的长视频评测，包含物理、交互与 3D 一致性三个评分轨道。

## 数据与环境

官方来源：[ziplab/WorldOlympiad](https://huggingface.co/datasets/ziplab/WorldOlympiad)。

```bash
hf download ziplab/WorldOlympiad \
  general_data.tar.gz gaming_data.tar.gz embodied_data.tar.gz \
  --repo-type dataset --local-dir "$WORLDAAKIT_DATA/worldolympiad"
```

将三个发布包分别解压到 `$WORLDAAKIT_DATA/worldolympiad/extracted/` 下的
`general/`、`gaming/`、`embodied/` 目录，保留各包内 `test_caption/` 与 `test/`
的相对位置。`data` 默认指向 `extracted/`，三个领域分别有 200、400、400 条任务。

评分使用 `worldaakit-worldolympiad`，按[固定上游版本](https://github.com/alibaba-damo-academy/WorldOlympiad/tree/bb2e240918d15d822250a33b3504672be545d10d)准备依赖。
评分资产包括 Qwen3-VL-8B、SAM3、DA3。示例还启用 CLIP interaction，需提供对应 checkpoint。

## 模型与运行

当前没有内置生成模型实现 `generation.worldolympiad.chunked_rollout`。先接入兼容 adapter：接收有序 `chunks`，
返回长视频及每段在生成视频中的实际起止时间 `timestamps`。

在[配置模板](../../../examples/worldolympiad/template.yaml)中设置模型 ID、端点、模型私有选项、数据与评分服务，在仓库根目录执行：

```bash
worldaakit suite setup --config examples/worldolympiad/template.yaml
worldaakit suite run --config examples/worldolympiad/template.yaml --preflight
```

报告各轨道分数与实际启用的轨道。`combined_score` 是可用归一化轨道分数的均值。
