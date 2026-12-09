# VidMan / CALVIN

**T4 动作推断、规划与应用效用** · `vidman-calvin` · CALVIN ABC→D 五任务链策略评测

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。

## 简介

`vidman-calvin` 接入 VidMan 论文中的 **CALVIN ABC→D 闭环评测**。作为独立 Benchmark 插件，它不加载特定策略权重，任何实现兼容 CALVIN 观测与动作契约的模型都可通过统一句柄参评。

官方来源：[VidMan 代码与配置](https://github.com/jirufengyu/VidMan/tree/72c4231d361447b543d7bd3982e8ce10597a88ed) · [CALVIN](https://github.com/mees/calvin/tree/fa03f01f19c65920e18cf37398a9ce859274af76) · [论文](https://arxiv.org/abs/2411.09153)

## 固定协议与来源

| 项目 | 定义 |
|---|---|
| VidMan | `jirufengyu/VidMan@72c4231d361447b543d7bd3982e8ce10597a88ed` |
| CALVIN | `mees/calvin@fa03f01f19c65920e18cf37398a9ce859274af76` |
| `calvin_env` | `1431a46bd36bde5903fb6345e68b5ccc30def666`（含固定 `tacto` 子模块） |
| 任务总体 | 官方 `get_sequences(1000)` + NumPy `1.26.3` 生成的完整 1,000 条序列 |
| 每条序列 | 5 个顺序语言子任务，任一子任务失败即结束当前链 |
| 每个子任务 | 重置模型状态，取官方 annotations 首条指令，最多 360 个环境步 |
| 重规划 | 每步查询模型并应用 1 个 7D 动作（`test_chunk_size=1`） |
| 成功判定 | 固定版本 CALVIN task oracle |

- 框架从校验过的官方源码中加载 `evaluate_sequence` 和 `rollout` 函数体，不导入上游训练与策略模块。
- 环境初始化使用官方发布的 `fake_dataset/validation/.hydra/merged_config.yaml` 场景配置与固定 `calvin_env` 资产（放在 `worldaakit_data/calvin/`），无需下载完整遥操作训练数据。
- 1,000 条任务序列随插件分发（SHA-256 `bb269ea3320c2c0854b35e4ac76ca39821b8752913e878981db5f15a83f601bd`，沿用 MIT 许可，详见 [THIRD-PARTY-NOTICES.md](../../../THIRD-PARTY-NOTICES.md#mit-license)）。`limit` 从该总体取前 N 条，初始条件保持有序键值对以确保 seed 复现。

## 模型接口

契约名为 `robot.calvin.rel_eef`，策略须提供带观测/动作端口声明的 `kind=call` endpoint（远程策略通过模型 adapter 的 `predict/reset` 接入）：

| 端口 | 内容 |
|---|---|
| `image` | 环境原尺寸 `rgb_static`（uint8 RGB），Benchmark 侧不做裁剪或归一化 |
| `wrist_image` | 环境原尺寸 `rgb_gripper`（uint8 RGB） |
| `robot_obs` | 官方 15D 状态：末端 xyz、Euler xyz、夹爪开度、7 个关节角、夹爪命令 |
| `prompt` | 当前子任务的语言指令 |
| 输出 `action` | 7D 相对笛卡尔动作：位置增量（3）+ Euler 增量（3）+ 夹爪（1） |

动作端口须声明 `controller=calvin.relative_cartesian`、`reference=delta`、`rotation=euler_xyz`、`rate_hz=30`、`replan_steps=1`、`components={position:3, rotation:3, gripper:1}`、`gripper=-1=close,+1=open`。CALVIN 按控制器默认尺度（位置 0.02 m、旋转 0.05 rad）解释增量，应用前按官方 wrapper 将夹爪 `>0` 映射为 `+1`，其余映射为 `-1`。

图像预处理、历史窗口、归一化与 action chunk 缓存留在模型 adapter 中。每个子任务开始时模型都会收到一次 `reset`。

## 环境与运行

PyBullet、CALVIN 及其渲染依赖需安装在独立的 `worldaakit-calvin` 环境（Python **3.10+**，作者原模型环境 Python 3.9 不可直接作为 Kit worker）：

```bash
conda create -n worldaakit-calvin python=3.10 -y
# 按固定 calvin_env 说明安装 PyBullet、EGL、Hydra/OmegaConf、OpenCV 及 pyhash==0.9.3
conda run -n worldaakit-calvin python -m pip install numpy==1.26.3
conda run -n worldaakit-calvin python -m pip install -e /path/to/WorldAAKit
```

- 渲染使用 CALVIN 原生 EGL 设备探测（可能编译上游 `egl_check`），容器环境可通过 `benchmark.options.egl_device` 显式指定 EGL 设备号。
- 已有环境可通过 `benchmark.options.environment` 指定 Python 解释器绝对路径。
- 当前未内置兼容的 CALVIN 策略权重。接入自定义策略后，替换[示例配置](../../../examples/vidman-calvin/vidman_calvin.yaml)中的 `your-calvin-policy`：

```bash
worldaakit catalog show --benchmark vidman-calvin
worldaakit suite plan --config examples/vidman-calvin/vidman_calvin.yaml --test
worldaakit suite setup --config examples/vidman-calvin/vidman_calvin.yaml --test
worldaakit suite run --config examples/vidman-calvin/vidman_calvin.yaml --test --preflight
```

默认 `shard_size=10`（100 个分片覆盖全部 1,000 条链），同一 lane 内模型会话保持常驻。`limit`、部分 `tasks` 或缩短 `max_steps` 均会将结果标记为诊断范围。

## 指标、证据与范围说明

- `success_rate_1`…`success_rate_5`：连续完成至少 1…5 个子任务的链数占比（0–1）。
- `average_length`：每条链平均完成的子任务数（0–5）。
- 仅在覆盖完整 1,000 条总体且每子任务 360 步时标记 `protocol_complete=true`。推理、渲染、oracle 或进程异常按任务失败处理，不折算为零分链。
- 每个任务额外产出 `robot.episode_trace` ZIP（内含 `worldaakit.vidman-calvin.trace/v1` schema 的 `events.jsonl` 与无损 `.npy` 观测数组）。
- **关于 OXE**：由于固定 VidMan 仓库未公开 OXE Table 7 完整 evaluator 与动作标准化配方，当前版本不注册 `vidman-oxe`。
