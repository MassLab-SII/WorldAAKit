# Physics-IQ Verified

**T2 世界生成与未来预测** · `physics-iq-verified` · 首帧图生视频 · 用实拍参考视频评估五秒物理过程

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页说明数据、评分环境、模型配置及全量运行，生成模型准备也可参考[生成模型](../generation.md#生成模型)。

## 简介

Physics-IQ Verified 包含 66 个物理场景，每个场景有左、中、右三个视角，共 **198 个生成任务**。每个任务使用一张 switch frame 和对应文字描述生成后续视频。评分器将生成视频与真实录像比较，衡量物体位置与运动变化，并根据重复实拍之间的差异归一化。[官方代码](https://github.com/google-deepmind/physics-IQ-benchmark) · [Verified 数据集](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified)

每个场景、视角有两次实拍，分别标为 `take-1` 和 `take-2`。生成使用 take 1 的 198 张首帧，评分使用两次实拍的 **396 条参考视频**。模型只接收提示词和首帧，参考视频留在 benchmark 侧。

## 入口

| 项目 | 内容 |
|---|---|
| Benchmark ID | `physics-iq-verified` |
| 协议 | `generation.image_text_to_video`（`i2v`），输入 `prompt` 与首帧 `image`，输出视频 |
| 评分 | 随包分发的 Physics-IQ 评分实现，无需评分模型 |
| 评分代码 | [`d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48`](https://github.com/google-deepmind/physics-IQ-benchmark/tree/d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48) |

Benchmark 负责数据、提示词、评测流程和评分，模型适配器负责加载、预处理和推理，两者通过上述协议交换输入和视频。

| `benchmark.options` | 默认值 | 说明 |
|---|---|---|
| `data` | `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified` | 数据根目录 |
| `environment` | `worldaakit-physics-iq` | 评分环境名称或绝对路径 |
| `prompt_setting` | `bpp` | 基础最佳实践提示词，还支持 `op`、`frozen_expanded` |
| `prompt_file`、`prompt_sha256` | 未设置 | 冻结扩写 JSON 路径与 SHA-256 |
| `use_asset_negative_prompt` | `true` | 使用扩写文件中的负面提示词 |
| `n_process` | `4` | 评分并行进程数 |
| `take` | `1` | 使用 take 1 首帧生成 |
| `run_name` | `physics-iq-run` | 评分文件名前缀 |
| `limit`、`allow_partial` | 全量、`false` | 不足 198 条时，`allow_partial=true` 只返回覆盖率并跳过官方评分 |

## 数据

从官方数据集下载首帧与 30 FPS 评分参考视频。以下固定 revision 为历史数据文件的下载记录版本，受限时先取得访问权限并执行 `hf auth login`。

```bash
hf download Anates-Labs-Research/Physics-IQ-Verified --repo-type dataset \
  --revision b65f567dd8446a4076c7f72446335b3c217a8464 \
  --include 'switch-frames/*' 'split-videos/testing/30FPS/*' \
  --local-dir "$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified"
```

```text
worldaakit_data/physics-iq/physics-IQ-benchmark-verified/
├── switch-frames/                 # 包含 198 张 take 1 输入首帧
└── split-videos/testing/30FPS/     # 396 条评分参考视频
```

模型只读取前 198 个 ID 的首帧，描述 CSV 与评分代码随包分发。检查首帧与参考视频：

```bash
python - <<'PY'
import os
from pathlib import Path

root = Path(os.environ['WORLDAAKIT_DATA']) / 'physics-iq/physics-IQ-benchmark-verified'
for identifier in range(1, 199):
    matches = list((root / 'switch-frames').glob(f'{identifier:04d}_switch-frames_anyFPS_*.jpg'))
    assert len(matches) == 1, f'switch frame {identifier:04d}: found {len(matches)}'
videos = list((root / 'split-videos/testing/30FPS').glob('*.mp4'))
assert len(videos) == 396, f'expected 396 reference videos, found {len(videos)}'
for identifier in range(1, 397):
    matches = list((root / 'split-videos/testing/30FPS').glob(f'{identifier:04d}_testing-videos_30FPS_*.mp4'))
    assert len(matches) == 1, f'reference {identifier:04d}: found {len(matches)}'
print('198 input frames and 396 reference videos found')
PY
```

## 提示词

`bpp` 是官方基础 Best Practice Prompt。Super 和 Edge 配置使用 `frozen_expanded`，以接近其公开对照的扩写 BPP 设置。Nano 配置使用基础 BPP。扩写文本采用 NVIDIA 公开资产，并非各模型公开提交的扩写文本原件。[Super/Nano 对照](https://github.com/google-deepmind/physics-IQ-benchmark/issues/75) · [Edge 对照](https://github.com/google-deepmind/physics-IQ-benchmark/issues/76)。

Super 和 Edge 的启动脚本自动下载固定版本的 198 条扩写文本并校验 SHA-256，也可预先运行：

```bash
bash examples/physics-iq-verified/download_prompts.sh
```

Super 使用资产中的正、负提示词，Edge 使用资产中的正面提示词和 YAML 中的固定负面提示词。基础与扩写配置分别运行。

## 环境与模型准备

主环境按[安装指南](../installation.md#安装主环境)准备。评分在 CPU 上运行，不需要评分模型或 GPU。准备 OpenCV 和 FFmpeg，并执行[H.264 编码检查](../environments.md#physics-iq)：

```bash
conda create -n worldaakit-physics-iq -c conda-forge --override-channels \
  python=3.10 opencv ffmpeg 'pandas>=2' 'numpy>=1.23.5' joblib pillow tqdm -y
conda run -n worldaakit-physics-iq python -m pip install -e .
export PHYSICS_IQ_ENV="$(conda run -n worldaakit-physics-iq python -c 'import sys; print(sys.prefix)')"
```

评分使用 OpenCV `avc1` 编码器、`ffmpeg` 和 `ffprobe`。参考视频处理需要 CPU 内存及临时磁盘空间，内存较少时在配置中将 `n_process` 设为 `1`。

准备对应模型权重及运行环境。权重版本和上游源码固定版本可按下表使用 `hf download <仓库> --revision <版本> --local-dir <目录>` 下载，源码环境按对应上游说明安装。每个环境中安装本项目的 `pip install -e .`。

| 模型 | 权重仓库及 revision | 推理环境与资产 |
|---|---|---|
| Wan2.2 I2V A14B | `Wan-AI/Wan2.2-I2V-A14B` / `206a9ee1b7bfaaf8f7e4d81335650533490646a3` | [Wan 环境](../environments.md)及 FlashAttention，代码随包分发 |
| Cosmos3 Super I2V | `nvidia/Cosmos3-Super-Image2Video` / `580f3f28e33ba93c8d464768876da8c322619aad` | cosmos-framework `cf5d68c00d97ccd2480a2320ed652b92dec63102`、Wan2.2 VAE、音频 tokenizer |
| Cosmos3 Edge | `nvidia/Cosmos3-Edge` / `344d602b128d1bbdacb43b08d0a3626f46343e29` | 同上 |
| Cosmos3 Nano | `nvidia/Cosmos3-Nano` / `e59a53c25979a090fa8706c9acc0c254a6e89b92` | 同上 |
| MiniMax H3 FL2VA | `MiniMaxAI/MiniMax-H3` / `42ed227ee7df40d41602854ae760620d6eb651fe` | SGLang 0.5.20 常驻 FL2VA 服务，权重含 `FL2VA/` |
| LingBot-World v2 causal-fast | `robbyant/lingbot-world-v2-14b-causal-fast` / `5c33dd40b213598c418fd25bff30fdbd23fd38a7` | `Robbyant/lingbot-world-v2` commit `1895d300d8ac936401689b26389f51cbd36530eb`，8 卡 |
| Seedance 2.5 | API 服务 | 设置对应服务地址和密钥，见 [Seedance 2.5](../models/seedance25.md) |
| Muse Video | 兼容 API 服务 | 设置服务地址和 `MUSE_VIDEO_API_KEY` 环境变量 |

Cosmos 使用的 Wan2.2 VAE 对应 `Wan-AI/Wan2.2-TI2V-5B` revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` 中的 `Wan2.2_VAE.pth`。[RBench 生成模型准备](rbench.md#各模型的权重与环境变量)列出其他模型的环境变量。

### Cosmos 音频 tokenizer

Cosmos 原生后端在加载视频模型时也会初始化音频 tokenizer。下载 NVIDIA 公开的 Nano tokenizer，然后使用固定版本的 cosmos-framework 转换为原生格式：

```bash
export COSMOS3_REPO=/absolute/path/to/cosmos-framework
export COSMOS3_ENV=/absolute/path/to/cosmos-environment
export COSMOS_AUDIO_ROOT="$WORLDAAKIT_MODELS/nvidia/Cosmos3-Nano-AudioTokenizer"
export COSMOS_AVAE_DIR="$COSMOS_AUDIO_ROOT/sound_tokenizer"

hf download nvidia/Cosmos3-Nano \
  --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 \
  --include 'sound_tokenizer/config.json' 'sound_tokenizer/diffusion_pytorch_model.safetensors' \
  --local-dir "$COSMOS_AUDIO_ROOT"

printf '%s  %s\n' \
  a8194162a0126753981aa81054ab14382f01776fcc56e96cde4867a87bf4e8da "$COSMOS_AVAE_DIR/config.json" \
  a4b6da5975bf89f6853fe589ad4752d281ac79fbdfad52ea90537fa080b4b9c2 "$COSMOS_AVAE_DIR/diffusion_pytorch_model.safetensors" \
  | sha256sum -c -

git -C "$COSMOS3_REPO" rev-parse HEAD
PYTHONPATH="$COSMOS3_REPO${PYTHONPATH:+:$PYTHONPATH}" "$COSMOS3_ENV/bin/python" -c \
  'import os; from cosmos_framework.inference.common.checkpoints import _materialize_avae_ckpt; _materialize_avae_ckpt(os.environ["COSMOS_AVAE_DIR"])'
```

`git rev-parse` 应输出上表的 cosmos-framework commit。转换生成 `avae_48k_noncausal_25hz_64ch.ckpt` 和同名 `.json`，供 Super、Edge、Nano 配置共用。已存在这两个文件时转换函数会复用它们。请使用新的输出目录执行首次转换。

## 模型配置与全量运行

以下每条命令执行 198 条生成，再运行 Verified 评分。YAML 路径相对于 `WorldAAKit/`，其他相对路径相对于 YAML 文件。输出分辨率由模型适配器和首帧比例确定，API 表中尺寸为请求值。

| 模型 | 配置 | 提示词与生成参数 |
|---|---|---|
| Wan2.2 I2V A14B | [physics-iq-verified.yaml](../../../examples/physics-iq-verified/physics-iq-verified.yaml) | 基础 BPP，81 帧、16 FPS、40 steps、guidance 5、shift 3，`size=480*832` 为面积上限，实际尺寸按输入图比例计算 |
| Cosmos3 Super I2V | [physics-iq-cosmos3-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-verified.yaml) | 扩写 BPP，121 帧、24 FPS、720、16:9、50 steps、guidance 3、shift 4.75、sigma max 80，去掉首帧 |
| Cosmos3 Edge | [physics-iq-cosmos3-edge-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-edge-verified.yaml) | 扩写 BPP，121 帧、24 FPS、480、16:9、20 steps、guidance 3.25、shift 12、sigma max 80，去掉首帧 |
| Cosmos3 Nano | [physics-iq-cosmos3-nano-verified.yaml](../../../examples/physics-iq-verified/physics-iq-cosmos3-nano-verified.yaml) | 基础 BPP，121 帧、24 FPS、720、16:9、50 steps、guidance 3、shift 4.75、sigma max 80，去掉首帧 |
| MiniMax H3 FL2VA | [physics-iq-minimax-h3-verified.yaml](../../../examples/physics-iq-verified/physics-iq-minimax-h3-verified.yaml) | 基础 BPP，请求 5 秒、短边 768、比例 auto，steps、guidance 使用服务默认值，帧数与 FPS 由服务决定 |
| LingBot-World v2 causal-fast | [physics-iq-lingbot-v2-verified.yaml](../../../examples/physics-iq-verified/physics-iq-lingbot-v2-verified.yaml) | 基础 BPP，静止相机，请求 93 帧、16 FPS，`480*832` 面积上限，评分取前 80 帧，4 个原生采样时间点、shift 10，无单独 guidance 参数 |
| Seedance 2.5 | [physics-iq-seedance2.5-verified.yaml](../../../examples/physics-iq-verified/physics-iq-seedance2.5-verified.yaml) | 基础 BPP，请求 5 秒、720p、比例 adaptive，帧数、FPS 和采样参数由服务决定 |
| Muse Video | [physics-iq-muse-video-verified.yaml](../../../examples/physics-iq-verified/physics-iq-muse-video-verified.yaml) | 基础 BPP，请求 5 秒、1280×720，帧数、FPS 和采样参数由服务决定 |
| VPP2 Stage-1 | [physics-iq-vpp2-stage1-verified.yaml](../../../examples/physics-iq-verified/physics-iq-vpp2-stage1-verified.yaml) | 基础 BPP，33 帧、6 FPS、30 steps、guidance 4、shift 3、`max_area=99841`，评分取前 30 帧 |

### Wan

```bash
export WAN22_CHECKPOINT=/absolute/path/to/Wan2.2-I2V-A14B
export WAN22_ENV=/absolute/path/to/wan-environment
export GENERATION_GPUS=0,1,2,3
bash examples/physics-iq-verified/run_wan22.sh
```

### Cosmos3

```bash
export COSMOS3_REPO=/absolute/path/to/cosmos-framework
export COSMOS3_ENV=/absolute/path/to/cosmos-environment
export COSMOS_WAN_VAE_PATH=/absolute/path/to/Wan2.2_VAE.pth
export COSMOS_AVAE_DIR=/absolute/path/to/sound_tokenizer
export COSMOS3_SUPER_CHECKPOINT=/absolute/path/to/Cosmos3-Super-Image2Video
export COSMOS3_EDGE_CHECKPOINT=/absolute/path/to/Cosmos3-Edge
export COSMOS3_NANO_CHECKPOINT=/absolute/path/to/Cosmos3-Nano

bash examples/physics-iq-verified/run_cosmos3_super.sh
bash examples/physics-iq-verified/run_cosmos3_edge.sh
bash examples/physics-iq-verified/run_cosmos3_nano.sh
```

按需执行所需模型的命令。`GENERATION_GPUS` 可指定显卡，默认 Super 使用 4 卡，Edge 和 Nano 使用 1 卡。`COSMOS_AVAE_DIR` 包含 `avae_48k_noncausal_25hz_64ch.ckpt` 和对应 JSON。

### MiniMax H3 FL2VA

按 [SGLang 安装教程](https://docs.sglang.io/docs/get-started/install)准备支持 MiniMax H3 的 SGLang 0.5.20 环境及 FFmpeg、ffprobe。启动常驻服务，并保持其运行：

```bash
export MINIMAX_CHECKPOINT=/absolute/path/to/MiniMax-H3
export MINIMAX_H3_ENV=/absolute/path/to/minimax-environment
export MINIMAX_BASE_URL=http://127.0.0.1:30010
CUDA_VISIBLE_DEVICES=0,1,2,3 "$MINIMAX_H3_ENV/bin/sglang" serve \
  --model-path "$MINIMAX_CHECKPOINT" --model-variant fl2va \
  --num-gpus 4 --ulysses-degree 4 --performance-mode speed \
  --host 127.0.0.1 --port 30010
```

在另一个终端进入 `WorldAAKit/`，设置同样的环境变量和 `PHYSICS_IQ_ENV`，然后运行：

```bash
bash examples/physics-iq-verified/run_minimax_h3.sh
```

服务进程需要能读取框架传入的首帧绝对路径，`MINIMAX_H3_ENV` 中需有 `ffmpeg` 和 `ffprobe`，或通过 `VIDEO_FFMPEG`、`VIDEO_FFPROBE` 指向可执行文件。

### LingBot

```bash
export LINGBOT_CHECKPOINT=/absolute/path/to/lingbot-world-v2-14b-causal-fast
export LINGBOT_REPO=/absolute/path/to/lingbot-world-v2
export LINGBOT_ENV=/absolute/path/to/lingbot-environment
export GENERATION_GPUS=0,1,2,3,4,5,6,7
bash examples/physics-iq-verified/run_lingbot_world_v2.sh
```

### Seedance 2.5

```bash
export SEEDANCE_BASE_URL=https://your-seedance-provider.example/v1
export SEEDANCE_API_KEY=your-api-key
export CONFIRM_PAID_GENERATION=1
bash examples/physics-iq-verified/run_seedance25.sh
```

请填写实际服务地址与密钥。模型服务端版本及未显式指定的生成参数由服务商决定，需随实际输出元数据一并记录。

### Muse Video

配置兼容 Muse Video 的 API 服务地址和密钥后运行。任务会产生费用；不要将密钥写入配置文件或提交到仓库。

```bash
export MUSE_VIDEO_BASE_URL=https://your-provider.example/v1
read -rs -p 'Muse API key: ' MUSE_VIDEO_API_KEY; echo
export MUSE_VIDEO_API_KEY
export CONFIRM_PAID_GENERATION=1
bash examples/physics-iq-verified/run_muse_video.sh
```

服务端模型版本与实际生成参数由服务商决定，请记录输出信息。

### VPP2

`vpp2-stage1-49f` 加载 Stage-1 权重，Physics-IQ 配置生成 **33 帧、6 FPS**，评分器保持原帧率取前 30 帧。RBench 配置仍使用 49 帧。按 [VPP2 环境与权重](rbench.md#vpp2-权重与环境)准备源码、Stage-1 权重和 Wan2.1 共享编码器/VAE，然后运行：

```bash
export VPP2_REPO=/absolute/path/to/video-prediction-policy-2
export VPP2_CHECKPOINT=/absolute/path/to/vpp2-video-stage1-49f.pth
export VPP2_WAN_MODEL_DIR=/absolute/path/to/Wan2.1-I2V-14B-480P
export VPP2_ENV=/absolute/path/to/vpp2-environment
worldaakit suite run --config examples/physics-iq-verified/physics-iq-vpp2-stage1-verified.yaml --preflight
```

历史独立实验直接编码前 30 帧。当前流程先保存 33 帧，再由评分器截取并重新编码前五秒，因此视频编码层面会有差异。

## 评分与结果

全量评分要求 198 条视频，每条至少五秒且帧率一致。评分器保持帧率截取前五秒。不足 198 条默认失败，设置 `allow_partial=true` 时只报告覆盖率并跳过官方评分。参考视频转换和二值 mask 在本次评分的私有缓存中生成。

| 指标 | 范围 | 计算方式 |
|---|---|---|
| `physics_iq_verified` | 0–100 | 按场景和视角计算四个归一化子分，分别裁剪到 0–1 后等权平均，再对所有场景视角取均值并乘 100，对应官方 `final_score_view` |
| `score_spatial_view` | 0–1 | 按视角归一化的 Spatial IoU 子分 |
| `score_spatiotemporal_view` | 0–1 | 按视角归一化的 Spatiotemporal IoU 子分 |
| `score_weighted_spatial_view` | 0–1 | 按视角归一化的 Weighted Spatial IoU 子分 |
| `score_mse_view` | 0–1 | 按视角归一化的 MSE 子分，越高越好 |
| `coverage` | 0–1 | 本次样本数除以 198 |
| `official_evaluator_skipped` | `1`（不足全量时） | 仅生成及覆盖率，未执行官方评分 |

运行单元中的 `scorecard.json` 和 `result.json` 包含汇总指标。`official/physics-iq-verified/summary.json` 保存评分汇总，`official/physics-iq-verified/evaluator/physics-IQ-benchmark-verified/results/` 保存逐场景 CSV 和 `<run_name>_metrics.json`。保留 YAML 的输出目录，重复运行可复用已完成的框架缓存。
