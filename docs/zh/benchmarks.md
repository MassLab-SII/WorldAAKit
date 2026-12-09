# 选择模型与 Benchmark

## 接入文档

数据、环境、权重与运行示例见[Benchmark 手册](benchmarks/README.md)，每个 benchmark 一篇，变体在同页说明。

## 按任务选择

先确定最终评分的对象，再检查模型端点。**WorldAA** 将**四大任务类别（T1–T4）**（按主要评测目标与输入输出形态划分 Benchmark）与**八个能力维度（C1–C8）**（视觉质量、设定与控制遵循、世界状态表征、时序动态演化、物理推理与合理性、因果与反事实推理、世界状态一致性、目标达成与下游效用）解耦组合。全部条目、各自的数据准备和运行命令见 [Benchmark 运行手册](benchmarks/README.md#按任务查找)。

![WorldAA 任务与能力分类体系（T1–T4、C1–C8 与五类模型范式）](../../assets/worldaa-taxonomy.png)

| WorldAA 任务类别 | 配对示例 |
|---|---|
| T1 世界基础理解 | PhysBench 用视觉问答模型理解已有观测。 |
| T2 世界生成与未来预测 | PhyGround 根据首帧和描述预测后续画面，评估物理规律。WorldModelBench 分别提供 T2V 与 I2V 协议。 |
| T3 交互式世界响应 | RBench 指定机器人操作，WBench 连续给出多轮控制指令，均评估生成的场景响应。World-in-World 在识别、问答、导航和操作四项闭环任务中评估模型预测的动作后果，统一列为一个 T3 Benchmark。 |
| T4 动作推断、规划与应用效用 | RoboDojo、RoboTwin 2.0 与 LIBERO 评估具身策略和工具型 Agent 的闭环执行成功率。 |

例如，“球从斜坡滚下”可以是 T2 视频的内容描述。给定当前场景并要求“把杯子推到右侧”，评杯子的响应属于 T3。若模型需要选择动作并把杯子实际推到目标位置，评执行成功率则属于 T4。

端点、版本和默认路径见[集成目录](catalog.md)。下面按模型接口列举配置。

## 生成类 Benchmark

| Benchmark | 输入与输出 | 评分依赖 | 开始配置 |
|---|---|---|---|
| `worldmodelbench-t2v` / `-i2v` | 文本 / 首帧 + 文本 → 视频 | VILA-EWM 裁判 | [worldmodelbench.yaml](../../examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml) |
| `phyground` | 首帧 + 文本 → 视频 | PhyJudge-9B 裁判 | [phyground.yaml](../../examples/phyground/phyground_wan2.2-5b.yaml) |
| `physics-iq-verified` / `-original` | 首帧 + 文本 → 视频 | 官方 GT、mask、FFmpeg，不需裁判 GPU | [Verified](../../examples/physics-iq-verified/physics-iq-verified.yaml) |
| `vbench2` | 文本 → 视频 | 18 个维度的官方评分模型和检测器 | [vbench2.yaml](../../examples/vbench2/vbench2_wan2.2-5b.yaml) |
| `rbench-i2v` | 首帧 + 操作文字 → 视频 | 本接入负责生成与官方导出 | [rbench-generation.yaml](../../examples/rbench/rbench-generation.yaml) |

完整样本数、默认裁判、分组与单位见[生成类评测](generation.md)。Physics-IQ 的两个版本分别报告。
VBench2 的普通维度和 Diversity 使用不同的采样规则，报告中需注明实际每条 prompt 的生成次数。见 [VBench 2.0 手册](benchmarks/vbench2.md)。
RBench 的官方评分通过独立评分入口完成，见其专题。

## 视觉理解与 Agent

`physbench` 等视觉理解与问答评测使用统一 `chat` 协议，本地 VLM 用其对应 adapter，`openai-chat` 可连接兼容所声明契约标志的 OpenAI 兼容服务。各任务支持的模型组合与数据准备方式见[视觉理解与问答评测](understanding.md)和[PhysBench 手册](benchmarks/physbench.md)。

`robodojo-roboprobe` 固定 Agent scaffold，比较的是该 scaffold 下的 chat 模型行为。Agent 系统、工具和预算会影响结果，应连同模型一起记录。

## 具身策略

LIBERO、RoboTwin、RoboDojo 使用不同观测与控制约定。先看[机器人配对表](robotics.md)，再查看具体模型与
Benchmark 的端口约束。需要核对动作空间、坐标系、旋转表示、夹爪方向、归一化、chunk 和执行频率。

不要通过补维、截断或猜测单位来使不兼容模型配上。训练相关预处理归模型，环境命令转换归 Benchmark。
官方协议需要的 seed、等待步数、任务覆盖和重规划设置在专题中说明。

## 运行前确认

```bash
worldaakit catalog show --model MODEL_ID
worldaakit catalog show --benchmark BENCHMARK_ID
worldaakit plan --model MODEL_ID --benchmark BENCHMARK_ID
```

`MODEL_ID` / `BENCHMARK_ID` 替换为表中实际 ID。使用真实配置后，再执行对应 `doctor`。
各 Benchmark 的具体硬件、环境与官方协议细则见对应专题手册。
