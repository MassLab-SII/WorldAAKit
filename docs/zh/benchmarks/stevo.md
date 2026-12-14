# StEvo-Bench

**T3 交互式世界响应** · 首帧图生视频 · 评估遮挡期间的状态演化、控制与视频质量

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页说明数据、评分和全量运行，模型权重与推理环境见[生成模型](../generation.md#生成模型)。

## 简介

StEvo 评估物体被纸板、窗帘或熄灯遮挡后，物理过程是否持续演化，并在恢复可见时呈现正确状态。每条任务提供生成提示词、首帧和评分判据。生成模型接收提示词与首帧。评分器结合任务判据和生成视频，判断观察控制、动作控制、状态演化、物理合理性及场景连贯性。[官方代码](https://github.com/jhanliufu-personal/STEVO-Bench)

本项目使用公开数据的 **221 条任务**，评分提示词与解析实现固定到官方代码 `fea2da8405c9983326ad4b029bd3079312f5a73a`，随 WorldAAKit 分发。

## 入口

| 项目 | 内容 |
|---|---|
| `stevo-i2v` | `generation.image_text_to_video`，输入原始 `video_WM` 与首帧，输出视频 |
| `stevo-camera` | `generation.camera_to_video`，输入首帧及相机内外参，默认使用 `camera_WM`，可通过 `prompt_field` 选择 `video_WM` |
| 本地结果裁判 | Qwen3.8-Flash-Next，通过 SGLang 的视频接口评分 |
| 官方网页裁判 | Gemini |

常用选项位于 `benchmark.options`：

| 选项 | 全量配置 | 说明 |
|---|---|---|
| `data` | `${STEVO_DATA}` | 数据根目录 |
| `ensemble_size` | `3` | 每个视频判据的投票数 |
| `camera_controlled` | I2V 为 `false`、camera 为 `true` | 是否使用相机控制判据 |
| `prompt_field` | I2V 为 `video_WM`、camera 为 `camera_WM` | 选择生成提示词，LingBot 固定相机示例使用 `video_WM` |
| `camera_motion` | `trajectory`，LingBot 示例为 `fixed` | 选择历史相机运动或固定相机，可用 `camera_actions` / `camera_mapping` 覆盖默认轨迹和映射 |
| `fallback_prompt` | camera 默认为 `true`，LingBot 示例为 `false` | 是否在相机提示词为空时回退到 `video_WM` |
| `judge` | `qwen-native-video-api` | 服务模型名、checkpoint、地址及视频参数，配置 `expected_checkpoint` 时通过 `/v1/models` 核对服务模型 ID |

## 数据

```bash
hf download JhanLiufu/StEvo-Bench --repo-type dataset \
  --revision c8ef434085b03e6c5d37ee3cc629d240eda16fdf \
  --local-dir "$WORLDAAKIT_DATA/stevo"
export STEVO_DATA="$WORLDAAKIT_DATA/stevo"
```

保留官方文件名及目录结构，初始图为 PNG 或 JPEG：

```text
stevo/
├── image_implied/<task_id>/<task_id>.yaml
├── image_implied/<task_id>/<task_id>_init_frame.<扩展名>
├── simple_trigger/<task_id>/<task_id>.yaml
└── simple_trigger/<task_id>/<task_id>_init_frame.<扩展名>
```

安装主环境后检查任务数和首帧引用：

```bash
python -c 'from worldaakit.benchmarks._backends.stevo.protocol import discover_tasks; import os; print("StEvo tasks:", len(discover_tasks(os.environ["STEVO_DATA"])))'
# 固定版本为 221 项。
```

全量配置覆盖两个目录的全部任务。生成沿用原始提示词和首帧。任务筛选使用 `benchmark.options.task_ids` 或 `limit`，结果同时记录实际覆盖数。

## 环境与裁判

```bash
conda activate worldaakit-core
python -m pip install -e '.[stevo]'
export STEVO_OUTPUT_DIR=/absolute/path/to/results/stevo
export STEVO_JUDGE_CHECKPOINT=/absolute/path/to/Qwen3.8-Flash-Next
export STEVO_JUDGE_API_MODEL="$STEVO_JUDGE_CHECKPOINT"
export STEVO_JUDGE_API_URL=http://127.0.0.1:18038/v1
```

参考裁判服务部署采用 **SGLang 0.5.20、BF16、8 卡张量并行**。视频以文件路径提交给服务，服务按 **1 FPS** 解码，`max_pixels=200704`，首帧单独提供。评分进程与裁判服务需能访问相同的媒体路径。服务启动方式如下：


```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m sglang.launch_server \
  --model-path "$STEVO_JUDGE_CHECKPOINT" --served-model-name "$STEVO_JUDGE_API_MODEL" \
  --host 127.0.0.1 --port 18038 --tp-size 8 --dtype bfloat16 \
  --mem-fraction-static 0.85 --context-length 32768 --max-running-requests 64 \
  --chunked-prefill-size 8192 --enable-multimodal --reasoning-parser qwen3 \
  --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 8 16 32 48 64 \
  --disable-prefill-cuda-graph --moe-runner-backend triton
```

状态演化要求三票全通过，其余四项按多数票，五项全部通过计为联合成功。每项视频判据投票三次，提示词与解析函数使用随包的官方实现。

## 例子

以下配置均覆盖 221 条任务，并使用上文的 Qwen 裁判。准备所选模型的环境变量后，将 `CONFIG` 指向对应 YAML 即可运行。

| 配置 | 被测模型／用途 | 生成设置 |
|---|---|---|
| [stevo-wan2.2-qwen.yaml](../../../examples/stevo/stevo-wan2.2-qwen.yaml) | Wan2.2 I2V A14B | 81 帧、16 FPS、40 steps、guidance=[3.5,3.5]、shift=5 |
| [stevo-cosmos3-super-qwen.yaml](../../../examples/stevo/stevo-cosmos3-super-qwen.yaml) | Cosmos Super | 189 帧、24 FPS、480、35 steps、guidance=6、shift=10 |
| [stevo-cosmos3-nano-qwen.yaml](../../../examples/stevo/stevo-cosmos3-nano-qwen.yaml) | Cosmos Nano | 同 Super |
| [stevo-cosmos3-edge-qwen.yaml](../../../examples/stevo/stevo-cosmos3-edge-qwen.yaml) | Cosmos Edge | 121 帧、24 FPS，其余同 Super |
| [stevo-minimax-h3-qwen.yaml](../../../examples/stevo/stevo-minimax-h3-qwen.yaml) | MiniMax H3 FL2VA | 常驻服务，请求 5 秒、短边 768、比例 auto |
| [stevo-seedance2.5-qwen.yaml](../../../examples/stevo/stevo-seedance2.5-qwen.yaml) | Seedance 2.5 | 请求 5 秒、720p、比例 adaptive |
| [stevo-matrix-qwen.yaml](../../../examples/stevo/stevo-matrix-qwen.yaml) | Matrix 相机条件生成 | 3 blocks、253 帧、16 FPS |
| [stevo-vpp2-qwen.yaml](../../../examples/stevo/stevo-vpp2-qwen.yaml) | VPP2 Stage-1 | 49 帧、6 FPS、30 steps、guidance=4、shift=3 |
| [stevo-lingbot-v2-qwen.yaml](../../../examples/stevo/stevo-lingbot-v2-qwen.yaml) | LingBot causal-fast，固定相机生成 | 253 帧、16 FPS，完整 `video_WM` |
| [stevo-muse-qwen.yaml](../../../examples/stevo/stevo-muse-qwen.yaml) | Muse Video | 请求 5 秒、1280×720，使用配置的兼容 API 服务 |
| [stevo-recorded-qwen.yaml](../../../examples/stevo/stevo-recorded-qwen.yaml) | 已有视频评分 | 读取原始视频及输入记录 |

各配置的模型环境变量如下。权重与环境准备见[生成模型](../generation.md#生成模型)及 [RBench 模型准备](rbench.md#各模型的权重与环境变量)。

| 模型 | 需要设置的变量 |
|---|---|
| Wan | `WAN_CHECKPOINT`、`WAN_ENV`、`WAN_GPUS` |
| Cosmos 三模型 | `COSMOS3_REPO`、`COSMOS3_ENV`、`COSMOS3_SUPER_CHECKPOINT`／`COSMOS3_NANO_CHECKPOINT`／`COSMOS3_EDGE_CHECKPOINT`、`COSMOS_WAN_VAE_PATH`、`COSMOS_AVAE_DIR`、`GENERATION_GPUS` |
| MiniMax | `MINIMAX_CHECKPOINT`、`MINIMAX_H3_ENV`、`MINIMAX_BASE_URL`，先按 [Physics-IQ 的 MiniMax 说明](physics-iq.md#minimax-h3-fl2va)启动服务 |
| Seedance | 配置 `SEEDANCE_BASE_URL`、`SEEDANCE_API_KEY`，见 [Seedance 2.5](../models/seedance25.md) |
| LingBot causal-fast | `LINGBOT_CHECKPOINT`、`LINGBOT_REPO`、`LINGBOT_ENV`、`LINGBOT_GPUS`（8 卡）、`VIDEO_FFMPEG` |
| Matrix | `MATRIX_RUNTIME`、`MATRIX_CHECKPOINT`、`MATRIX_WAN_DIR`、`MATRIX_DA3_DIR`、`MATRIX_ENV` |
| VPP2 | `VPP2_REPO`、`VPP2_CHECKPOINT`、`VPP2_WAN_MODEL_DIR`、`VPP2_ENV`、`VPP2_GPUS` |
| Muse Video | `MUSE_VIDEO_BASE_URL`、`MUSE_VIDEO_API_KEY` |
| 已有视频 | `STEVO_RECORDED_DIR`、`STEVO_SOURCE_MODEL` |

Cosmos 和 MiniMax 还需设置 `VIDEO_FFMPEG`、`VIDEO_FFPROBE` 为可执行文件绝对路径。Cosmos 示例保留完整输出帧，不执行 Physics-IQ 的首帧移除或五秒截取。

例如使用 Wan，准备好[官方后端环境](../environments.md#wan-官方后端)、权重和上文裁判服务后：

```bash
export WAN_CHECKPOINT="$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN_ENV=/absolute/path/to/wan-environment
export WAN_GPUS=0,1,2,3,4,5,6,7
CONFIG=examples/stevo/stevo-wan2.2-qwen.yaml
# CONFIG=examples/stevo/stevo-cosmos3-edge-qwen.yaml
# CONFIG=examples/stevo/stevo-minimax-h3-qwen.yaml
# CONFIG=examples/stevo/stevo-seedance2.5-qwen.yaml
# CONFIG=examples/stevo/stevo-muse-qwen.yaml

worldaakit suite plan --config "$CONFIG"
worldaakit suite setup --config "$CONFIG"
worldaakit suite doctor --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

以上命令覆盖 221 条任务。更换模型时选择表中对应 YAML，并按[生成模型说明](../generation.md#生成模型)准备权重与环境变量。保留配置、输入和输出目录后重新执行，可复用已验证的成功阶段。

生成和评分也可分开运行：先加 `--skip-score` 生成视频，再用 `--score-from /absolute/path/to/generation/run` 复用预测并评分。也可通过辅助脚本运行 `examples/stevo/run.sh wan22|matrix|muse|recorded plan|setup|doctor|run [--test]`（`--test` 默认最多 8 条）。已有视频按 `recorded/<task_id>/vision.mp4` 与 `input.json`（记录实际 prompt、首帧路径）组织，使用 recorded 示例导入。

Muse 使用兼容视频 API 服务。将 `MUSE_VIDEO_BASE_URL` 设置为服务的 API 根地址（包括 `/v1`），并通过 `MUSE_VIDEO_API_KEY` 提供密钥。选择 `examples/stevo/stevo-muse-qwen.yaml` 后，按上面的命令运行即可生成并评分全部 221 条任务。生成参数为 `seconds: 5`、`size: 1280x720`，使用原始 `video_WM` 和首帧。

## 结果

`scorecard.json`、`result.json` 的 `metrics` 保存下列指标，单位为 %：

| 指标 | 计算方式 |
|---|---|
| `paper_state_progress_all_pct` | 状态演化通过数 ÷ 已评分数，对应官网 State Progress 单项 |
| `paper_physical_plausibility_all_pct` | 无物理异常数 ÷ 已评分数 |
| `paper_coherence_all_pct` | 连贯性通过数 ÷ 已评分数 |
| `paper_observation_control_all_pct`、`paper_action_control_all_pct` | 对应控制项通过数 ÷ 已评分数 |
| `paper_joint_control_and_task_success_all_pct` | 五项全部通过数 ÷ 已评分数 |
| `paper_task_success_controlled_pct` | 五项全部通过数 ÷ 两个控制项均通过数 |

`paper_dataset_coverage` 为已评分数除以数据任务数。`official/<benchmark_id>/summary.json` 保存汇总，`per_task/<task_id>/labels.json` 保存逐票判定、提示词和原始回答。`upstream_` 字段另保存公开代码的多数票口径。
