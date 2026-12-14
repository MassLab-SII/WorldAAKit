# RBench

**T3 交互式世界响应** · `rbench-i2v` · 首帧图生视频 · 五类机器人任务、四类机器人本体的 Qwen 评分与运动指标

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页说明各模型单轮全量实验的配置与「生成 → Qwen 评分 → 运动评分 → 九类汇总」流程。模型安装见[生成模型](../generation.md#生成模型)，独立环境见[环境指南](../environments.md)。

## 简介

RBench 提供 **650 条图片与英文指令**，评估视频中机器人执行指定操作的能力。五类任务各 50 条，四类本体各 100 条。输入使用 `prompt detailed`，该字段为空时使用 `prompt`。适配器去除文本首尾空白。指令中的首帧约束原样保留。模型接收 `prompt` 和 `image`，返回视频。任务分组、评分问题和指标留在 benchmark 侧。

[官方代码与论文入口](https://github.com/DAGroup-PKU/ReVidgen/tree/b03df27f0376faa148dcd8cd620a1989a32ca979) · [固定数据版本](https://huggingface.co/datasets/DAGroup-PKU/RBench/tree/6bdccf349ff5a8f68302428351e94f34ecd62450)

| 分组 | 内容 | 数量 |
|---|---|---:|
| `common_manipulation` | 常规操作 | 50 |
| `long-horizon_planning` | 长程规划 | 50 |
| `multi-entity_collaboration` | 多实体协作 | 50 |
| `spatial_relationship` | 空间关系 | 50 |
| `visual_reasoning` | 视觉推理 | 50 |
| `dual_arm`、`single_arm`、`quad`、`humanoid` | 双臂、单臂、四足、人形 | 各 100 |

## 入口

准备所选模型、Qwen 裁判及运动评分环境后，使用 [run_full.py](../../../examples/rbench/run_full.py) 启动完整评测。它通过框架已有 SuiteRunner 顺序执行生成、Qwen、运动评分和最终汇总，自动传递 manifest 和结果目录：

```bash
python examples/rbench/run_full.py examples/rbench/wan2.2-a14b.yaml --setup --preflight
```

更换模型时替换配置路径为后文对应 YAML。统一运行所在机器需同时具备所选模型和裁判所需 GPU。现有评分配置使用 4 张 H200 141 GB，LingBot 生成使用 8 卡。`--setup` 准备各阶段声明的固定源码，`--preflight` 在生成开始前检查全部阶段环境。所有阶段使用同一批视频。模型负责加载、预处理和推理，benchmark 负责数据和评分，通过 `generation.image_text_to_video`（endpoint `i2v`）连接。

输出 `rbench-full.json`，包含最终指标以及生成、Qwen、motion、汇总结果目录，默认位于所选 YAML 的输出目录下 `evaluation/`。可通过 `RBENCH_SCORE_OUTPUT_DIR` 指定独立评分输出根目录。某阶段失败会停止后续阶段。修复后重跑同一命令，沿用框架的预测和评分缓存。全量视频不足 650 条时停止在评分之前。统一入口直接评分模型返回的视频。当外部生成视频需要预处理，或 API 模型（如 Seedance）有缺失样本时，使用下方分阶段流程先完成视频准备和覆盖率核对。

常用选项位于 `benchmark.options`。

| 选项 | 默认值／作用 |
|---|---|
| `data` | `$WORLDAAKIT_DATA/rbench`，包含 `imgs/` 和 `prompts/` |
| `groups` | 全部九组，可用一个组名或组名列表 |
| `limit` | 全量，仅生成入口可使用 |
| `prompt_setting` | `detailed`，另可选 `original` |
| `export_name` | `GeneratedVideo`，视频与分数目录中的模型标签 |
| `judge_model`、`judge_revision` | Qwen3-VL-235B-A22B-Instruct 与下述固定权重版本 |
| `max_new_tokens` | `1024` |
| `gpus`、`max_memory_gib` | 评分 GPU 及每卡加载显存上限，与生成模型的 GPU 选项分开 |
| `checkpoints` | motion 入口的权重根目录 |
| `results_sources` | 已有 Qwen 结果目录，或「组名 → 目录」映射 |
| `motion_results` | combined 入口的 motion 结果目录，或覆盖四类本体的映射 |

当前示例每条输入生成一次。论文采用每条输入三次生成取平均。结果中记录 `replicates: 1`、`protocol_complete: false`，报告时注明单轮。生成时长与帧率由模型配置决定，全量设置见[逐模型生成配置](#逐模型生成配置)。

## 数据

```bash
export RBENCH_DATA="$WORLDAAKIT_DATA/rbench"
hf download DAGroup-PKU/RBench --repo-type dataset \
  --revision 6bdccf349ff5a8f68302428351e94f34ecd62450 \
  --include 'imgs/**' 'prompts/**' --local-dir "$RBENCH_DATA"
```

```text
rbench/
├── prompts/
│   ├── common_manipulation_prompts.json
│   └── <group>_prompts.json       # 共 9 个文件
└── imgs/
    ├── common_manipulation/common_manipulation_0001.jpg
    └── <group>/<case_id>.<ext>    # 以 JSON 的 image_path 为准，共 650 张
```

安装主环境后，校验各组数量、ID、图片引用和 SHA256，保存输入清单：

```bash
python - <<'PY'
import hashlib, json, os
from pathlib import Path
from worldaakit.benchmarks._backends.rbench.official import GROUP_COUNTS, prompts
root = Path(os.environ['RBENCH_DATA']).resolve()
inventory = []
for group in GROUP_COUNTS:
    for row in prompts(root, group):
        image = (root / 'imgs' / row['image_path']).resolve()
        assert image.is_relative_to(root / 'imgs') and image.is_file(), image
        text = row.get('prompt detailed') or row.get('prompt')
        assert isinstance(text, str) and text.strip(), row['name']
        inventory.append(dict(case_id=row['name'], group=group, prompt=text.strip(),
                              image=str(image), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
assert len(inventory) == len({r['case_id'] for r in inventory}) == 650
Path('rbench-input-inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2))
print('650 inputs verified; rbench-input-inventory.json written')
PY
```

RBench 评分脚本由 `suite setup` 按 ReVidgen commit **`b03df27f0376faa148dcd8cd620a1989a32ca979`** 拉取。生成入口只需要数据。评分环境还使用该源码下的 `eval/`、`pkgs/`。离线 GPU 节点应先在联网节点完成 setup。

## 环境

### 主环境与生成器

按[安装指南](../installation.md#安装主环境)创建 `worldaakit-core` 并安装 `pip install -e .`。主环境负责 CLI、数据和任务记录。生成模型可用独立环境。下面准备 Wan A14B 示例所需的环境与权重：

```bash
conda create -n worldaakit-wan python=3.10 -y
conda run -n worldaakit-wan python -m pip install -e '.[wan]'
conda run -n worldaakit-wan python -m pip install flash-attn --no-build-isolation
hf download Wan-AI/Wan2.2-I2V-A14B \
  --revision 206a9ee1b7bfaaf8f7e4d81335650533490646a3 \
  --local-dir "$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN22_A14B_CHECKPOINT="$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B"
export WAN22_ENV=worldaakit-wan
```

FlashAttention 构建需要与 Torch/CUDA 匹配的 toolkit，已有兼容环境可直接用其绝对路径。Wan 官方后端固定到 `Wan-Video/Wan2.2@42bf4cfaa384bc21833865abc2f9e6c0e67233dc`，随框架分发，权重采用官方格式。其他已接入生成器的权重、环境和 API 设置见[逐模型配置](../../../examples/rbench/README.md)及[生成模型](../generation.md#生成模型)。Seedance 密钥通过 `.env` 的 `SEEDANCE_API_KEY` 提供，见 [Seedance 2.5](../models/seedance25.md)。

### 各模型的权重与环境变量

按所选行设置变量。`*_ENV` 可以是 Conda 环境名或已安装对应官方依赖的环境绝对路径，各环境都需能导入本仓库的 `worldaakit`。Cosmos 在其环境中加载官方 pipeline，MiniMax 由常驻服务加载，LingBot 由八卡 torchrun 加载。环境准备后先运行所选配置的 `suite doctor`。

| 模型 | 配置使用的变量／准备内容 |
|---|---|
| Wan A14B | `WAN22_A14B_CHECKPOINT`、`WAN22_ENV`，上面的下载与安装命令，4 卡 |
| Cosmos Super／Nano／Edge | `COSMOS3_REPO` 指向 cosmos-framework，`COSMOS3_ENV`，`COSMOS3_SUPER_CHECKPOINT`／`COSMOS3_NANO_CHECKPOINT`／`COSMOS3_EDGE_CHECKPOINT`，`COSMOS_WAN_VAE_PATH` 指向 Wan VAE，`COSMOS_AVAE_DIR` 包含 `avae_48k_noncausal_25hz_64ch.ckpt` 和同名 JSON，`GENERATION_GPUS` 指定可见卡 |
| MiniMax H3 | `MINIMAX_H3_CHECKPOINT`（含 `FL2VA/`）、`MINIMAX_H3_ENV`（SGLang 0.5.20）、`MINIMAX_H3_BASE_URL`，服务与客户端均能访问输入图片绝对路径，PATH 中有 ffmpeg/ffprobe |
| LingBot Causal Fast | `LINGBOT_V2_REPO`、`LINGBOT_V2_ENV`、`LINGBOT_V2_CHECKPOINT`（含 `transformers/`、T5、VAE）、`LINGBOT_FFMPEG`（可执行文件绝对路径），8 卡 |
| Muse Video | `.env` 设置 `MUSE_VIDEO_API_KEY`，`MUSE_VIDEO_BASE_URL` 指向兼容网关，并发 10 |
| Seedance 2.5 | `.env` 设置 `SEEDANCE_API_KEY`，配置并发 5 |
| VPP2 Stage-1 | `VPP2_REPO`、`VPP2_CHECKPOINT`（49f checkpoint 文件）、`VPP2_WAN_MODEL_DIR`、`VPP2_ENV`，准备步骤见 [VPP2 权重与环境](#vpp2-权重与环境) |

固定版本如下。权重可用 `hf download <仓库> --revision <版本> --local-dir <目录>` 下载到上述对应的 checkpoint 目录。安装源码环境时使用表中的固定 commit，并按该版本上游 README 安装依赖。Cosmos 音频 tokenizer 的下载与转换见 [Physics-IQ 模型准备](physics-iq.md#cosmos-音频-tokenizer)。

| 模型 | 权重仓库／revision | 源码 commit |
|---|---|---|
| Cosmos Super I2V | `nvidia/Cosmos3-Super-Image2Video`／`580f3f28e33ba93c8d464768876da8c322619aad` | cosmos-framework `cf5d68c00d97ccd2480a2320ed652b92dec63102` |
| Cosmos Nano | `nvidia/Cosmos3-Nano`／`e59a53c25979a090fa8706c9acc0c254a6e89b92` | 同上 |
| Cosmos Edge | `nvidia/Cosmos3-Edge`／`344d602b128d1bbdacb43b08d0a3626f46343e29` | 同上 |
| MiniMax H3 FL2VA | `MiniMaxAI/MiniMax-H3`／`42ed227ee7df40d41602854ae760620d6eb651fe` | SGLang 服务版本 0.5.20 |
| LingBot Causal Fast | `robbyant/lingbot-world-v2-14b-causal-fast`／`5c33dd40b213598c418fd25bff30fdbd23fd38a7` | `Robbyant/lingbot-world-v2` `1895d300d8ac936401689b26389f51cbd36530eb` |

MiniMax 的生成 YAML 连接服务。在 SGLang 0.5.20 环境的另一个进程中启动服务并保持运行，再执行生成套件：

```bash
export MINIMAX_H3_BASE_URL=http://127.0.0.1:30010
conda activate "$MINIMAX_H3_ENV"
CUDA_VISIBLE_DEVICES=0,1,2,3 sglang serve \
  --model-path "$MINIMAX_H3_CHECKPOINT" --model-variant fl2va \
  --num-gpus 4 --ulysses-degree 4 --performance-mode speed \
  --host 0.0.0.0 --port 30010
```

服务请求固定 `short_edge=768`、`aspect_ratio=auto`、`duration_seconds=5`。历史请求未显式指定服务端 steps／guidance，复现时采用固定服务版本的默认值，并保存 `/model_info` 和 `/server_info`。LingBot 使用 `causal_fast` 原生采样路径、静止相机条件、93 帧原始生成、`chunk_size=4`、`local_attn_size=18`、`sink_size=6`、面积上限 `480*832`，导出前 80 帧／16 FPS。steps／guidance 没有作为请求参数传入。

### VPP2 权重与环境

VPP2 使用 [官方代码](https://github.com/roboterax/video-prediction-policy-2/tree/a103a1e1784d3e45014549a82238894d3ed85959)的 Stage-1 零样本视频预测路径。模型 ID 为 `vpp2-stage1-49f`，仅接收图片与文本，输入不附加机器人模板。生成 49 帧、6 FPS，保留原生 8.1667 秒跨度，30 steps、guidance 4、sigma shift 3、`max_area=99841`，由上游按原图比例缩放。此路径加载 Stage-1 视频 DiT 和 Wan2.1 共享编码器/VAE，不加载动作策略。

```bash
export VPP2_REPO=/absolute/path/to/video-prediction-policy-2
export VPP2_WAN_MODEL_DIR="$WORLDAAKIT_MODELS/Wan-AI/Wan2.1-I2V-14B-480P"
export VPP2_CHECKPOINT="$WORLDAAKIT_MODELS/Haodong082399/VPP2/checkpoints_video/vpp2-video-stage1-49f.pth"
export VPP2_ENV=worldaakit-vpp2

git clone https://github.com/roboterax/video-prediction-policy-2.git "$VPP2_REPO"
git -C "$VPP2_REPO" checkout a103a1e1784d3e45014549a82238894d3ed85959
conda create -n worldaakit-vpp2 python=3.10 -y
conda activate worldaakit-vpp2
# 先按该固定源码的 docs/robodojo.md 安装匹配 CUDA 的 Torch/Torchvision。
python -m pip install -r "$VPP2_REPO/requirements.txt"
# 在 WorldAAKit 仓库根目录安装框架基础依赖：
python -m pip install -e .
conda activate worldaakit-core

hf download Haodong082399/VPP2 \
  --revision 04824ddb3aae11f13db50984ed7d540c3b77dd9f \
  --include 'checkpoints_video/vpp2-video-stage1-49f.pth' \
  --local-dir "$WORLDAAKIT_MODELS/Haodong082399/VPP2"
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  --revision 6b73f84e66371cdfe870c72acd6826e1d61cf279 \
  --include 'config.json' 'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' \
    'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth' 'google/umt5-xxl/**' \
  --local-dir "$VPP2_WAN_MODEL_DIR"
sha256sum "$VPP2_CHECKPOINT"
```

Stage-1 文件 SHA256 应为 `7c39effb224318c24584b07c866f465d1d6e080cf79fbc812aba5f3388e08f9f`。适配器在加载时核对源码 commit 和 checkpoint SHA256，在返回视频前完整解码并核对 49 帧、6 FPS。参数及源码身份写入生成 provenance。checkpoint 约 65.6 GB，首次加载包含文件哈希校验。

### Qwen 裁判

```bash
conda create -n worldaakit-rbench-vlm python=3.10 -y
conda run -n worldaakit-rbench-vlm python -m pip install -e '.[hf]'
conda run -n worldaakit-rbench-vlm python -m pip install \
  openai opencv-python qwen-vl-utils pandas scipy scikit-learn matplotlib tqdm
hf download Qwen/Qwen3-VL-235B-A22B-Instruct \
  --revision 710c13861be6c466e66de3f484069440b8f31389 \
  --local-dir "$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct"
export RBENCH_JUDGE_MODEL="$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct"
export RBENCH_VLM_ENV=worldaakit-rbench-vlm
```

参考部署配置：4 张 H200（141 GB），`device_map=auto`，`max_new_tokens=1024`，加载前 `torch.manual_seed(42)`（Torch 2.6.0+cu124、Transformers 5.15.1）。框架在 `judge_evidence.json` 中保存实际软件版本、`generation_config`、设备映射及视频哈希。采样策略继承权重的 generation config，不额外改为贪心解码。替换 GPU 布局时相应设置 `benchmark.options.gpus` 和 `max_memory_gib`。

### 运动评分

motion 使用独立环境，避免 Q-Align 的依赖与 Qwen3-VL 共用。按固定上游的安装顺序准备源码包：

```bash
git clone https://github.com/DAGroup-PKU/ReVidgen.git /absolute/path/to/ReVidgen
git -C /absolute/path/to/ReVidgen checkout b03df27f0376faa148dcd8cd620a1989a32ca979
export REVIDGEN=/absolute/path/to/ReVidgen
conda create -n worldaakit-rbench-motion python=3.10.18 -y
conda activate worldaakit-rbench-motion
python -m pip install torch==2.5.1 torchvision==0.20.1
cd "$REVIDGEN/pkgs/Grounded-Segment-Anything"
python -m pip install -e segment_anything
python -m pip install --no-build-isolation -e GroundingDINO
python -m pip install -r requirements.txt
cd "$REVIDGEN/pkgs/Grounded-SAM-2"
python -m pip install -e .
cd "$REVIDGEN/pkgs/Q-Align"
python -m pip install -e .
cd "$REVIDGEN/pkgs"
python -m pip install -r requirements.txt
# 回到 WorldAAKit 仓库根目录：
cd /absolute/path/to/WorldAAKit
python -m pip install -e .
conda activate worldaakit-core
hf download DAGroup-PKU/RBench --repo-type dataset \
  --revision 6bdccf349ff5a8f68302428351e94f34ecd62450 \
  --include 'checkpoints/**' --local-dir "$WORLDAAKIT_MODELS/rbench"
export RBENCH_MOTION_CHECKPOINTS="$WORLDAAKIT_MODELS/rbench/checkpoints"
export RBENCH_MOTION_ENV=worldaakit-rbench-motion
```

保留 checkpoint 层级：`BERT/google-bert/bert-base-uncased/`、`GroundingDino/groundingdino_swinb_cogcoor.pth`、`SAM/sam2.1_hiera_large.pt`、`Cotracker/scaled_offline.pth`、`q-future/one-align/`。GroundingDINO 扩展需要 CUDA 编译环境。正式评分前执行 `suite setup`、`suite doctor`。结果中保存脚本与权重所对应的输入证据。

## 例子

### 选择模型并运行完整评测

正式生成使用 [wan2.2-a14b.yaml](../../../examples/rbench/wan2.2-a14b.yaml)：40 steps、`size=1280*720`、`max_area=921600`、81 帧、16 FPS、UniPC、shift 5、guidance [3.5,3.5]。RBench [论文附录 C.2](https://arxiv.org/html/2601.15282v1#A3.SS2) 对 Wan A14B 采用 1280×720、81 帧、16 FPS 和官方默认参数，固定 Wan 源码的 `configs/wan_i2v_A14B.py` 中默认 steps 为 40。VPP2 配置设置 seed 42，与历史全量实验一致；其他模型配置使用适配器默认值。

以下配置均覆盖九组 650 条输入，每条生成一次，没有 `limit`。选择一行设置 `CONFIG`，准备对应模型环境后执行同一套命令。导出标签由 YAML 自动读取，表中仅列出其值供查阅。

| 模型 | CONFIG | RBENCH_EXPORT_NAME |
|---|---|---|
| Wan2.2 I2V A14B | `examples/rbench/wan2.2-a14b.yaml` | `Wan2.2-A14B` |
| Cosmos 3 Super | `examples/rbench/cosmos3-super.yaml` | `Cosmos3-Super-I2V` |
| Cosmos 3 Nano | `examples/rbench/cosmos3-nano.yaml` | `Cosmos3-Nano-I2V` |
| Cosmos 3 Edge | `examples/rbench/cosmos3-edge.yaml` | `Cosmos3-Edge-I2V` |
| MiniMax H3 FL2VA | `examples/rbench/minimax-h3.yaml` | `MiniMax-H3` |
| LingBot World 2.0 Causal Fast | `examples/rbench/lingbot-v2.yaml` | `LingBot-World-2` |
| Seedance 2.5 | `examples/rbench/seedance2.5.yaml` | `Seedance-2-5` |
| Muse Video | `examples/rbench/muse-video.yaml` | `Muse-Video-5s` |
| VPP2 Stage-1 | `examples/rbench/vpp2-stage1.yaml` | `VPP2-Stage1-49f` |

```bash
# 示例为 Wan；其他模型按上表替换 CONFIG。
CONFIG=examples/rbench/wan2.2-a14b.yaml
python examples/rbench/run_full.py "$CONFIG" --setup --preflight
```

统一入口从模型 YAML 取得数据路径、prompt 设置和导出标签，用户无需手动设置中间的 `RBENCH_VIDEOS`、`RBENCH_QWEN_RESULTS`、`RBENCH_MOTION_RESULTS`。每个模型使用独立输出目录。同一配置和输出目录重跑会复用已完成记录。各模型的生成设置见[逐模型生成配置](#逐模型生成配置)。

### 分阶段执行与已有视频评分（高级）

下面的注册 ID 是同一个 RBench 流程的阶段入口，供独立生成、分机器评分或复用历史结果时使用。统一命令内部调用这些阶段，使用者无需分别启动。

| 注册 ID | 执行内容 | 完整性要求 |
|---|---|---|
| `rbench-i2v` | 生成并导出视频 | 全量 650 条 |
| `rbench-qwen-local` | 五类任务与每类本体的三项 Qwen 指标 | 完整任务组 50 条／本体组 100 条 |
| `rbench-motion-local` | 四类本体运动幅度与平滑度 | 完整本体组 100 条 |
| `rbench-qwen-combined` | 采用 Qwen 与 motion 结果，计算惩罚后的本体分数及九类均值 | 全部九组、同一批 650 条视频 |


```bash
export RBENCH_VIDEOS=/absolute/path/to/generation-run/official/rbench/manifest.json
# RBENCH_EXPORT_NAME 保持与上表所选模型一致。
export RBENCH_SCORE_OUTPUT_DIR=/absolute/path/to/outputs/rbench-score-$RBENCH_EXPORT_NAME
# 本页环境准备部分设置裁判及运动权重和环境变量。
# RBENCH_JUDGE_MODEL、RBENCH_VLM_ENV、RBENCH_MOTION_CHECKPOINTS、RBENCH_MOTION_ENV
worldaakit suite plan --config examples/rbench/rbench-scoring.yaml
worldaakit suite setup --config examples/rbench/rbench-scoring.yaml
worldaakit suite doctor --config examples/rbench/rbench-scoring.yaml
worldaakit suite run --config examples/rbench/rbench-scoring.yaml --preflight
# 从上一步两个实际运行目录分别取得 official/rbench：
export RBENCH_QWEN_RESULTS=/absolute/path/to/qwen-run/official/rbench
export RBENCH_MOTION_RESULTS=/absolute/path/to/motion-run/official/rbench
worldaakit suite setup --config examples/rbench/rbench-combined.yaml
worldaakit suite run --config examples/rbench/rbench-combined.yaml --preflight
```

评分套件通过 `recorded-i2v` 核对已有视频的 prompt 和初始图。Qwen 与 motion 分别使用独立环境，按 suite 调度顺序执行。使用原生成模型及相同参数时，也可按[分阶段运行](../phased-evaluation.md)用 `--score-from` 复用生成目录。combined 要求全九组，通过 `results_sources` 采用已评表，无需再生成或调用裁判。评分入口不接受 `limit` 或 `--test`。

## 裁判输入与评分

评分脚本和提示词来自固定 ReVidgen 的 `eval/5_tasks/*.py`、`eval/4_embodiments/{1,2,3}_*.py`。框架复用这些脚本的提示词、生成与解析函数，只替换模型加载绑定以复用一次加载的 Qwen。视频按官方 prompt 顺序别名为 `0001.mp4` 等，评分后映射回 case ID。

Qwen 接收**帧网格图片和评分文本**，媒体通过图片输入。各任务先均匀抽取最多 16 帧，再拼网格：空间关系用 3 帧，其余四类任务用 6 帧。本体稳定性用首尾 2 帧，物理合理性、任务一致性用 6 帧。历史单轮流程使用相同上游函数，处理规则以对应固定脚本为准。

| 指标 | 计算方式／分母 |
|---|---|
| 每类任务 `*_qwen_score` | 50 条原始 1–5 分的 `(s−1)/4` 均值 |
| `all_tasks_qwen_score` | 五类共 250 条归一化分数的均值 |
| 本体 Qwen 三指标 | RSS（主体稳定性）1–15，PSS（物理合理性）、TAC（任务一致性）1–5，各组 100 条原始分的均值 |
| motion | GroundingDINO／SAM 定位机器人，CoTracker 计算 `perceptible_amplitude_robotic_manipulator`，Q-Align 计算 `motion_smoothness_score`。各本体 100 条取均值 |
| 本体最终分 | 官方脚本归一化 RSS 为 `(s−1)/14`，PSS／TAC 为 `(s−1)/4`，`TC=(PSS+TAC)/2`，`VQ=max(0,0.8×RSS+0.2×MS−P(MA)−C)`。本体分为上游表中 `TC`、`VQ` 的组均值再等权平均 |
| 九类总分 | `(五类任务分之和 + 四类本体最终分之和) / 9`，各类别等权 |

幅度惩罚 `P(a)`：`a<0.05` 时为 `0.1−a+0.1`，`0.05≤a<0.1` 时为 `0.1−a`，其余为 0。一致性惩罚 `C`：从稳定性细项取 B/C/D/E 等级对应 0.2/0.4/0.6/0.8，机器人和物体两项均非零时取其均值，其余取机器人项。归一化、幅度阈值 0、细项解析与三位小数舍入均沿用 `8_summarize_robot_results.py`，最终读取它的 `MEAN` 行。MS 保持 0–1，MA 由原算子输出，校验接受非负有限值。

### 覆盖率、缺失和续跑

生成结果的 `coverage = generated_videos / 650`。评分入口按完整组处理：缺一条则整组进入排除记录。`judged_videos` 统计完整已评组的视频数，`vlm_score_rows` 全量为 `250 + 400×3 = 1450`，motion 全量为 400。框架在 `metadata.generation_coverage` 中记录选定样本数、参与评分数、拒绝／跳过／组不完整的条数和 `excluded_samples`，其中 `generation_coverage` 的分母是本次选定样本数。生成入口的 `metrics.coverage` 分母固定为 650，见 `scorecard.json` 和 `result.json`。九类总分要求 650 条全部覆盖。

预测按 case ID 续跑，Qwen 按完整分数表缓存于 `.state/rbench/judge/`。缓存身份包含裁判 revision、输出上限、seed、官方提示词、脚本及视频哈希，`--no-cache` 发起重新评分。`results_sources` 只采用身份一致且无重复、无缺失、数值有效的表。运动结果还要核对 `motion_evidence.json` 中的脚本、prompt、视频与结果哈希。未完成的 Qwen 表重算该表，motion 当前实现按所选组重新运行脚本。

## 结果

下面的路径相对于 suite 输出中对应的实际运行单元（CLI 输出该目录）：

| 路径 | 内容 |
|---|---|
| `artifacts/cases.jsonl`、`artifacts/predictions.jsonl` | 框架保存的任务输入、预测与来源信息 |
| `official/rbench/manifest.json` | case ID、生成 prompt、初始图、导出视频及模型来源 |
| `official/rbench/data/<export>/<group>/videos/<case_id>.mp4` | 官方结构的视频导出 |
| `official/rbench/results/5_tasks/<export>/<group>/qwen_local/results.csv` | 五类任务逐条分数与理由 |
| `official/rbench/results/4_embodiments/<export>/<group>/VQA/qwen_local/<metric>/results.csv` | 三项具身 Qwen 评分 |
| `official/rbench/results/4_embodiments/<export>/<group>/motion/results.json` | 运动指标 |
| `official/rbench/judge_evidence.json`、`motion_evidence.json` | 裁判／运动评分来源与输入哈希 |
| `official/rbench/qwen_summary.json`、`motion_summary.json` | 分阶段汇总 |
| `official/rbench/aggregation/`、`aggregation_evidence.json`、`full_summary.json` | 官方归一化、惩罚、全九类汇总及证据 |
| `scorecard.json`、`result.json` | 框架指标、覆盖率、排除记录与元信息 |

## 逐模型生成配置

下表列出各模型的全量生成参数。时长按实际封装帧率计算，所有行采用 detailed prompt（缺失时 original 回退）、单次生成。未记录的字段逐项列出，API 请求尺寸和实际返回尺寸分开记录。

| 模型 | 时长、帧数、FPS | 尺寸或面积设置 | steps／guidance |
|---|---|---|---|
| Wan2.2 I2V A14B，720p 单轮 | 81 帧／16 FPS = 5.0625 s | `size=1280*720`，`max_area=921600`，按首帧比例取整 | 40／[3.5,3.5]，UniPC，shift 5 |
| Cosmos 3 Super、Nano、Edge 官方后端 | 81 帧／16 FPS = 5.0625 s | resolution 480，aspect_ratio `16,9`，实际尺寸依原生输出 | 35／6.0，关闭 prompt upsampling |
| MiniMax H3 | 请求 5 s，dual_arm 已验样本 124 帧／24 FPS，文件约 5.175 s | 该组已验样本 1024×768，其他长宽比按输出探测 | 历史绑定未记录 steps／guidance |
| LingBot World 2.0 Causal Fast | 80 帧／16 FPS = 5 s | dual_arm 已验样本 720×544，其他组按原生比例 | 历史绑定未记录 steps／guidance |
| Seedance 2.5 | 请求 5 s，646/650 条完成 | 请求没有显式固定统一尺寸，服务返回尺寸／帧率逐条探测 | 服务未提供 steps／guidance |
| Muse Video | 请求 5 s；评分使用前 5 s | 请求 `1280x720`，实际尺寸随返回视频 | API 未传 steps／guidance，并发 10 |
| VPP2 Stage-1 | 49 帧／6 FPS = 8.1667 s，原生预测跨度 | `max_area=99841`，官方 resize | 30／4，sigma shift 3 |

三个 Cosmos 示例显式设置 35 steps 和 guidance 6.0，VPP2 的 RBench 配置使用历史全量实验的 seed 42，其他生成示例使用适配器默认 seed。VPP2 checkpoint 为 `vpp2-video-stage1-49f.pth`，SHA256 `7c39effb224318c24584b07c866f465d1d6e080cf79fbc812aba5f3388e08f9f`，代码 `a103a1e1784d3e45014549a82238894d3ed85959`，使用 [Stage-1 生成配置](../../../examples/rbench/vpp2-stage1.yaml)，与其他模型同样通过统一评测入口运行。

### 全量结果校验

全量运行结束后，可从 `rbench-full.json` 的 `metrics.leaderboard_nine_category_avg` 读取总分，也可在 combined 运行单元的 `official/rbench/full_summary.json` 中读取 `metrics.leaderboard_nine_category_avg`，乘以 100 得到百分比。核对结果时请一并确认 650 条视频、1450 条 Qwen 记录、400 条 motion 记录、九个类别分数及实际有效样本覆盖率。

### Muse Video

在主环境准备带 `libx264` 编码器的 FFmpeg，设置 `MUSE_VIDEO_BASE_URL` 和 `MUSE_VIDEO_API_KEY`。配置请求每条 5 秒、尺寸 `1280x720`、并发 10。完整流程使用：

```bash
python examples/rbench/run_full.py examples/rbench/muse-video.yaml \
  --setup --preflight --first-five-seconds
```

视频处理保留原片；5 秒视频直接评分，10 秒视频按原帧率取前 5 秒，以无损 H.264 保存并完整解码校验。处理后的 manifest 和原片／评分片 SHA256 写入评分输出目录的 `prepared-videos/`。历史全量实验包含 632 条原生 5 秒视频、18 条取前 5 秒的视频，共 650 条。

### 已有有效样本汇总

Seedance 历史实验使用 646 条有效视频，排除 `multi-entity_collaboration_0046`、`quad_0081`、`humanoid_0001`、`humanoid_0094`。九类分数分别按该类有效样本求均值，再对九类等权平均。

已有有效样本的 Qwen 表和运动指标可通过以下命令汇总。在安装了 pandas、numpy 的框架环境运行，`REVIDGEN` 指向本页固定 commit 的源码：

```bash
python examples/rbench/aggregate_available.py \
  --data "$RBENCH_DATA" --repo "$REVIDGEN" \
  --manifest /absolute/path/to/subset_manifest.json \
  --summary /absolute/path/to/qwen_available_summary.json \
  --motion /absolute/path/to/motion-available \
  --output /absolute/path/to/combined-available
```

`subset_manifest.json` 包含 `included`（按官方顺序排列的 `case_id`、`group`）、`excluded`（case ID 列表）和 `denominator`。两份清单合计覆盖官方 650 条。Qwen 汇总包含 `model`（导出标签）、`denominator`、`excluded_cases` 和 `score_sources`；后者以 任务组名或 `<group>/<metric>` 为键，保存 CSV 的 `path` 与 `sha256`。五类任务的 metric 为组名，本体为三项 Qwen 指标名；稳定性表使用有效样本顺序的 `0001.jpeg` 等别名。

运动目录按 `<group>/motion/results.json` 和 `<group>/motion_evidence.json` 组织。证据包含 `upstream_commit`、`count`、`source_manifest_sha256` 和 `motion_results_sha256`。运动表的 `index` 保留原始官方 prompt 序号。工具校验这些身份与哈希，调用固定官方本体汇总脚本，并从任务 CSV 重新计算任务分数。

结果写入 `partial_full_summary.json`：`denominator`、`coverage`、`excluded_cases`、逐类分数及 `available_nine_category_avg`。完整 650 条生成与评分使用上文统一入口；此命令汇总已经完成评分的有效样本。
