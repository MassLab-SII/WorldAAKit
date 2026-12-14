# 分阶段运行：先生成，后评分

生成和评分可以在不同机器上进行：API 生成节点不需要裁判环境，GPU 评分节点不需要 API key、
生成模型及其环境。两段使用同一份 suite 配置和普通 `run` / `suite run` 入口，没有单独的交接格式：
**运行目录本身就是交接物**。

![跨生成节点与评分节点的分阶段执行流程](../../assets/worldaakit-pipeline.png)

## 命令

```bash
# 第一台机器：完成视频生成或闭环仿真并跳过最终评分（重复执行同一命令会续跑未完成样本、恢复已接受的 API 任务）
python -m worldaakit suite run --config suite.yaml --skip-score

# 把打印出的运行目录（或 suite 的 output_dir）复制到评分节点，然后：
python -m worldaakit suite doctor --config suite.yaml --score-from ./generation-run
python -m worldaakit suite run    --config suite.yaml --score-from ./generation-run
```

单个组合同理：`worldaakit run --model ... --benchmark ... --skip-score`，评分时加
`--score-from DIR`。`plan/setup/doctor` 也接受这两个参数，只检查本段实际执行的阶段所需的依赖。

## 语义

- `--skip-score` 执行到评分前的所有阶段（T1 与生成类为 `cases → predict`，机器人闭环评测为完整 rollout），跳过最终 `evaluate`，完成后在终端打印运行目录和下一条 `--score-from` 命令。
- `--score-from DIR` 从指定归档读取封存的样本和预测。传入单个运行目录可精确选择一次生成，传入父目录可在其下查找匹配记录。评分阶段仍可复用输出目录中的历史评分。所有调用模型的阶段（`predict`、rollout、
  native 任务）**只复用、不执行**：找不到身份完全一致的记录时该阶段失败，评分被阻断，绝不补生成。
  模型类只用于读取静态 spec 和 `classify`，不会构造、准备或启动模型。
- 显式指定归档时会核对来源：adapter id、去掉运行期选项后的配置选项、参数、端口绑定以及上游产物内容摘要都一致，且产物 SHA-256 校验通过。改了生成参数或模型选项就不会命中旧预测。
- 当 `cases` 选项与归档一致时，样本阶段会直接复用，评分节点不需要原始数据。由于阶段身份不包含代码版本号，升级评分代码或修改评分选项后，请使用 `--score-from DIR --no-cache` 对归档预测重新评分，避免复用旧评分结果。
- `--score-from DIR --no-cache` 使用归档中的样本和预测重新评分。父目录内存在多次生成时，按同一次运行的有效样本与预测匹配。传入确切运行目录可固定来源。
- 需求按阶段计算：cases 自己检查数据，predict 只需要模型的环境，evaluate 只需要 benchmark 的
  评分环境。因此生成节点不必安装裁判，评分节点不必安装生成环境。

## 文件

每次运行的目录是自包含的：cases 引用的输入文件（如首帧图像）和模型产出都按内容寻址存放在
`artifacts/objects/`，阶段记录在 `evidence/stages/`。整个目录可以复制或移动到其他路径和机器，
复用时会自动重定位其中记录的绝对路径。

付费 API 的回执是跨运行的持久状态，放在 suite `output_dir` 下的 `.state/`（Seedance 可用
`cache_dir` 另行指定）。只交接评分所需的运行目录即可。若要在另一台机器上继续**未完成**的付费任务，
需要把整个 `output_dir` 一起移动。不要传输 `.env`。

## 异步 API：并发、预算与续跑

异步模型使用模型选项控制执行，这些选项属于运行期选项，修改后不影响缓存身份：

| 选项 | 默认 | 行为 |
|---|---:|---|
| `concurrency` | 1 | 同时处理的样本数，包含轮询和收集 |
| `submit_interval_seconds` | 适配器默认（通用 0，Seedance 5） | 新提交之间的最小间隔 |
| `max_new_tasks` | 不限 | 本次运行新建任务的上限，0 表示只恢复已有任务 |

同一 suite 中，模型 ID 与选项相同的多个 benchmark 共享一个新任务预算，达到上限后已接受的任务
仍会轮询和收集。提交前先持久化意图，提交后保存 Operation，提交结果不明时不会自动重提。

模型通过唯一的 `classify(error, options=...)` 决定单样本失败的处理：

- `Excluded(code, message)`：明确排除（如审核拒绝），`permanent=False` 表示可随策略重开的排除
  （如配置启用的超时跳过）。只有 `allow_scoring=True` 的排除可以缩小评分分母。
- `Deferred(message)`：留到下一轮，阻断评分。
- `None`：致命错误，停止放行新任务，已接受的任务继续完成。

评分只使用成功样本，`result.json` 的 `metadata.generation_coverage` 记录选中、评分、拒绝、跳过、
分组不完整的数量和逐样本原因。全部样本都被排除时不出分。benchmark 可用
`scoring_exclusions(cases, unavailable)` 声明因同组样本缺失而无法独立评分的成功样本（如 VBench2
Diversity 的完整分组）。

Seedance 的 `retry_failed_samples`、`skip_timeouts`、`retry_unknown_submissions` 等续跑策略见
[Seedance 2.5](models/seedance25.md#并发限速与续跑)。这些策略选项会改变预测身份：换策略后需重新执行
`--skip-score`，已接受的任务按回执恢复，不会重复提交。
