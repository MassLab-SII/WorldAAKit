# 评测工作流

一次评测从确定协议开始：选模型与 Benchmark，准备数据和执行环境，确认计划后运行，再解释指标与覆盖率。
本页把单个组合、suite、子集、续跑与分机评分放到同一流程中。

## 1. 选择组合

```bash
worldaakit catalog list
worldaakit catalog show --model wan2.2-ti2v-5b
worldaakit catalog show --benchmark worldmodelbench-i2v
```

看 endpoint 的 protocol、输入输出端口和参数 schema。多份契约都能匹配时显式指定 `--protocol`。
任务类别见[评测选择](benchmarks.md)，模型默认权重路径见[集成目录](catalog.md)。

## 2. plan：检查要执行什么

```bash
worldaakit plan --model mock --benchmark mock
worldaakit suite plan --config examples/mock/suite.yaml
```

| 状态 | 下一步 |
|---|---|
| `runnable` | 准备检查或运行 |
| `needs_setup` | 看依赖报告，补齐源码、环境或资产 |
| `not_applicable` | 按原因改选 endpoint、模型或 Benchmark |
| `blocked` | 解决缺失的裁判配置、不可获得的协议或其他明确阻塞 |

`plan` 只检查兼容性与依赖状态，不安装依赖也不启动模型，会在输出根目录记录规划证据。

## 3. setup 与 doctor：准备和检查

```bash
worldaakit suite setup --config my-suite.yaml --test
worldaakit suite doctor --config my-suite.yaml --test
```

`setup` 根据插件的 `Runtime` 声明准备固定源码、补丁、锁和可创建的环境，检查资产，
`doctor` 检查准备状态。模型权重和需要申请访问的数据按对应说明获取，不是 setup 的通用自动下载项。
目标环境需要可导入框架与 adapter。

三类依赖可以分别准备：`cases` 需要样本数据，`predict` 需要被测模型，`evaluate` 需要评分代码与裁判。
因此 `--skip-score` 不要求评分依赖，`--score-from` 不要求启动被测模型。

## 4. run：先小样本，再全量

```bash
worldaakit suite run --config my-suite.yaml --test --preflight
worldaakit suite run --config my-suite.yaml --preflight
```

`--preflight` 在执行前检查该计划全部依赖，包括命中缓存的阶段。普通 run 可以跳过缓存阶段的执行环境准备，
已归档的成功结果不一定还保留当时环境，因此是否使用 preflight 取决于你是否要检查全部环境。

单个组合没有 `--test`：

```bash
worldaakit run --model mock --benchmark mock --benchmark-option limit=1
```

分组任务与仿真子集遵循专题规则。VBench2 的 test 模式保留完整 Diversity 组，LIBERO 用任务和 episode
配置限定诊断运行。子集结果应按子集解释，完整比较要保留官方分组、重复次数与聚合方式。

## 5. 运行失败或中断后续跑

修复错误后，重复同一命令，保持 `output_dir`、模型、样本与结果相关配置一致。
框架搜索成功阶段缓存，并按适配器支持的粒度恢复已完成样本、API 回执或仿真 episode 检查点。

| 情况 | 恢复依据 |
|---|---|
| 成功阶段 | 声明身份 + 产物 SHA-256 |
| 普通预测部分完成 | 已记录的样本预测 |
| 已接受的异步 API 任务 | 持久化 Operation / 回执 |
| 无状态多轮模型 | 已完成的逐轮调用 |
| 有状态多轮模型 | 完整 episode，未完成会话按协议重启 |
| 官方 harness | 该插件的任务/episode 检查点和采样状态约定 |

失败阶段本身不作为成功缓存。`--no-cache` 强制重算，不能作为付费 API 的常规恢复方式。
对“提交结果不明”的任务，先查看对应 API 专题的处理策略。

## 6. 生成与评分分开

```bash
worldaakit suite run --config my-suite.yaml --skip-score
worldaakit suite run --config my-suite.yaml --score-from /copied/generation-results
```

第二步所有调用被测模型的阶段只复用匹配记录，缺失即失败。
复制完整运行目录即可评分。若要在另一台机器继续未完成的 API 任务，还需迁移输出根目录里的 `.state/`。
详细步骤见[分阶段运行](phased-evaluation.md)。

## 7. 解读并保存结果

单个组合检查 `scorecard.json`、`result.json`、逐样本产物和覆盖率，suite 再看 `run.json` 的各 cell 状态。
一个 cell 报错后 suite 会记录该 cell 的失败并继续其他组合。
`not_applicable` cell 保留在汇总中但不计入整体失败，`blocked` 或执行失败的 cell 会使运行汇总失败。
执行 `suite plan` 后，请在输出中查看每个 cell 的具体状态（`runnable`、`needs_setup`、`blocked` 或 `not_applicable`）。

报告时保留模型与 Benchmark 版本、权重版本、数据 split、生成参数、裁判身份、覆盖率、任务协议与 seed。
结果文件和搬移规则见[输出与缓存](results.md)，按错误定位见[排错](troubleshooting.md)。
