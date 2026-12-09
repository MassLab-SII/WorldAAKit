# VBench 2.0

**T2 世界生成与未来预测** · `vbench2` · 文本生成视频 · 18 个维度、5 个大类，评测视频的内在真实性（intrinsic faithfulness）

所有命令在仓库根目录执行，先完成[公共准备](README.md#公共准备)。本页只介绍 benchmark 侧的数据、评分环境与权重，
被测模型的环境见对应模型文档。

## 简介

VBench 2.0（[论文](https://arxiv.org/abs/2503.21755) ·
[官方代码 `fd18b3d`](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/VBench-2.0)）
用 1,230 条英文 prompt 覆盖 18 个维度。每个维度调用自己的官方评分器，评分器包括视频 VLM、LLM、跟踪、光流和检测模型。
官方评分代码随包分发在 `benchmarks/_backends/vbench2/_vendor/`，固定在上述 revision。

| 大类 | 维度（prompt 数） |
|---|---|
| Human Fidelity | Human_Anatomy (120) · Human_Identity (46) · Human_Clothes (75) |
| Creativity | Diversity (10) · Composition (53) |
| Controllability | Dynamic_Spatial_Relationship (69) · Dynamic_Attribute (91) · Motion_Order_Understanding (99) · Human_Interaction (100) · Complex_Landscape (30) · Complex_Plot (60) · Camera_Motion (108) |
| Commonsense | Motion_Rationality (58) · Instance_Preservation (57) |
| Physics | Mechanics (57) · Thermotics (50) · Material (50) · Multi-View_Consistency (97) |

大类分数是其维度的均值，`Total_Score` 是五个大类分数的均值（0–1），与[官方排行榜](https://huggingface.co/spaces/Vchitect/VBench_Leaderboard/blob/e9dbab668a7adba693b8ff6964787ea2124fff3f/app.py#L678)一致。

## 入口

| 项目 | 内容 |
|---|---|
| Benchmark ID | `vbench2` |
| 协议 | `generation.text_to_video`：输入 `prompt`，输出一个视频 |
| 评分环境 | 独立 conda 环境 `worldaakit-vbench2`，由 `environment` 选项指定（见[环境](#环境)） |
| 版本 | `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490-all-v5` |

常用选项：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `environment` | `vbench2` | 评分环境：conda 环境名、环境目录或解释器路径 |
| `gpu` | `0` | 评分 GPU，如 `0,1,2,3`，每张卡运行一个评分分片 |
| `limit` | 全量 | 按官方顺序取前 N 条，各维度轮流取样 |
| `test_mode` | `false` | 每维取首个 prompt，覆盖全部 18 维，共 37 条视频，`--test` 会自动开启 |
| `prompt_variant` | `raw` | 官方记录的原始英文 `prompt_en`，增强文本仅在显式指定 `vbench2_aug` 或 `wanx_aug` 时使用 |
| `samples_per_prompt` | `1` | 普通维度每条 prompt 生成的视频数，Seedance 2.5 使用 `1`，本地模型示例使用 `3` |
| `diversity_samples_per_prompt` | `20` | Diversity 每条 prompt 生成的视频数，至少 2 |
| `seed` | `42` | 基础 seed，多次采样的 seed 由它确定地派生 |
| `data` | `$WORLDAAKIT_DATA/vbench2` | 数据根目录 |

评分权重的路径选项见[评分权重](#评分权重)。完整选项见[集成目录](../catalog.md#数据与权重的默认位置)。

## 数据

从官方仓库一次下载评测标注和完整的 `prompts/` 目录，包含中英文提示词、两套增强提示词和分维度标注。

```bash
VBENCH_DATA="$WORLDAAKIT_DATA/vbench2"
VBENCH_SRC=$(mktemp -d)
git -C "$VBENCH_SRC" init -q
git -C "$VBENCH_SRC" remote add origin https://github.com/Vchitect/VBench.git
git -C "$VBENCH_SRC" sparse-checkout set --no-cone '/VBench-2.0/prompts/' '/VBench-2.0/vbench2/VBench2_full_info.json'
git -C "$VBENCH_SRC" fetch --depth 1 --filter=blob:none origin fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
git -C "$VBENCH_SRC" checkout --detach FETCH_HEAD
mkdir -p "$VBENCH_DATA"
cp -R "$VBENCH_SRC/VBench-2.0/prompts" "$VBENCH_SRC/VBench-2.0/vbench2/VBench2_full_info.json" "$VBENCH_DATA/"
```

```text
worldaakit_data/vbench2/
├── VBench2_full_info.json
└── prompts/
```

## 环境

VBench2 的 18 个维度共用一个评分环境。从 WorldAAKit 根目录执行以下命令。在 Linux x86_64 上，PyTorch、Torchvision、FlashAttention 和 MMCV 均使用预编译的 CUDA 包。

```bash
CONDA_OVERRIDE_CUDA=12.6 conda create -y -n worldaakit-vbench2 --override-channels -c conda-forge \
  python=3.10 pip 'ffmpeg=*=gpl*' numpy=1.26 pytorch-gpu=2.5.1 torchvision=0.20.1 \
  'mmcv=2.2.0=cuda120*' flash-attn=2.7.2
conda activate worldaakit-vbench2
python -m pip install uv

uv pip install -e . 'torch==2.5.1' 'torchvision==0.20.1' 'numpy==1.26.4' 'setuptools<81' wheel \
  transformers==4.51.0 peft==0.15.2 qwen-vl-utils==0.0.8 sentencepiece protobuf==3.20.3 \
  mmengine==0.10.7 mmdet==3.0.0 mmyolo==0.6.0 lvis==0.5.3 timm==0.4.12 \
  albumentations==1.4.19 opencv-python-headless==4.10.0.84 scenedetect==0.6.5.2 \
  decord imageio easydict yacs termcolor einops shortuuid gdown==5.2.0 \
  'llava @ https://github.com/LLaVA-VL/LLaVA-NeXT/archive/79ef45a6d8b89b92d7a8525f077c3a3a9894a87d.zip' \
  'ms-swift @ https://github.com/Vchitect/VBench/archive/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490.zip#subdirectory=VBench-2.0/vbench2/third_party/Instance_detector'
uv pip install --no-deps retinaface-pytorch==0.0.8 \
  'cotracker @ https://github.com/facebookresearch/co-tracker/archive/82e02e8029753ad4ef13cf06be7f4fc5facdda4d.zip'
uv pip install --no-deps --no-build-isolation \
  'yolo-world @ https://github.com/AILab-CVC/YOLO-World/archive/4826695a84ce370dad7fe4cb555a6c7162f3751d.zip'

# 按 VBench2 上游说明调整检测包的 MMCV 版本上限。
sed -i "s/^mmcv_maximum_version = '2.1.0'/mmcv_maximum_version = '2.3.0'/" \
  "$CONDA_PREFIX"/lib/python3.10/site-packages/{mmdet,mmyolo}/__init__.py
# LLaVA 注册可选的 Llama 3 模板时只查询本地分词器缓存。
sed -i 's/return AutoTokenizer.from_pretrained(tokenizer_id)$/return AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)/' \
  "$CONDA_PREFIX/lib/python3.10/site-packages/llava/conversation.py"
conda deactivate
```

`CONDA_OVERRIDE_CUDA=12.6` 让 Conda 在无 GPU 的安装节点上也能选择 CUDA 构建。评分节点需要兼容的 NVIDIA 驱动。

准备好下方列出的本地资产后即可离线评分。

在 suite 配置中指定这个环境即可，评分时由框架在隔离 worker 中调用它：

```yaml
benchmark:
  id: vbench2
  options:
    environment: ${VBENCH2_ENV:-worldaakit-vbench2}
    gpu: ${JUDGE_GPU:-0}
```

`worldaakit suite doctor` 与 `--preflight` 在评分环境中检查以下内容，不会下载缺失文件：

- CUDA、LLaVA/Swift/CoTracker v2 的导入
- `lvis==0.5.3` 与 LVIS 元信息
- MMCV/Torchvision NMS 算子
- FFmpeg 的 libx264 编码
- 全部评分模块与权重文件

## 评分权重

所有权重统一放在 `$WORLDAAKIT_MODELS` 下。下表的默认位置与对应选项一一对应，按此布局下载后，配置中无需写任何路径。

| 维度 | 资产 | 选项 | 默认位置（`$WORLDAAKIT_MODELS/` 下） |
|---|---|---|---|
| 内容与推理类 12 维¹ | LLaVA-Video-7B-Qwen2 | `judge` | `lmms-lab/LLaVA-Video-7B-Qwen2` |
| 同上 | SigLIP | `vision_tower` | `google/siglip-so400m-patch14-384` |
| Complex_Plot、Complex_Landscape、Human_Interaction、Motion_Order_Understanding | Qwen2.5-7B-Instruct | `qwen` | `Qwen/Qwen2.5-7B-Instruct` |
| Camera_Motion、Multi-View_Consistency | CoTracker2 | `cotracker_checkpoint` | `facebook/cotracker/cotracker2.pth` |
| Multi-View_Consistency | RAFT things | `raft_checkpoint` | `VBench2/raft_model/models/raft-things.pth` |
| Human_Identity | ArcFace | `arcface_checkpoint` | `Vchitect/VBench-2.0_models/Human_Identity/resnet18_110.pth` |
| Human_Identity | RetinaFace | `retinaface_checkpoint` | `VBench2/retinaface/retinaface_resnet50.pth` |
| Human_Anatomy | CLIP | `clip` | `openai/clip-vit-base-patch32` |
| Human_Anatomy | YOLO-World XL | `yolo_checkpoint` | `Vchitect/VBench-2.0_models/Human_Anatomy/YOLO-World/yolo_world_v2_xl_obj365v1_goldg_cc3mlite_pretrain-5daf1395.pth` |
| Human_Anatomy | 人体/脸/手异常检测器 | `anatomy_{human,face,hand}_checkpoint` | `Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/{human,face,hand}.pth` |
| Human_Anatomy | LVIS 标注与类别文本 | `anatomy_data_root` | `VBench2/YOLO-World/data` |
| Instance_Preservation | 官方实例异常 LoRA | `instance_adapter` | `VBench2/instance_anomaly_detector/model` |
| Instance_Preservation | Qwen2.5-VL-3B-Instruct 基座 | `instance_model_root` | `Qwen/Qwen2.5-VL-3B-Instruct`（相对于 `$WORLDAAKIT_MODELS`） |
| Diversity | VGG19 | `vgg19_checkpoint` | `VBench2/vgg19-dcbb9e9d.pth` |

¹ Human_Clothes、Composition、Dynamic_Spatial_Relationship、Dynamic_Attribute、Motion_Rationality、Mechanics、Thermotics、Material，以及 Qwen 一行的 4 维。

预检查按 benchmark 的全部 18 维核对资产。即使 `limit` 只选中了部分维度，也需要备齐上表全部资产。

Hugging Face 资产：

```bash
for repo in lmms-lab/LLaVA-Video-7B-Qwen2 google/siglip-so400m-patch14-384 \
            Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-VL-3B-Instruct openai/clip-vit-base-patch32; do
  hf download "$repo" --local-dir "$WORLDAAKIT_MODELS/$repo"
done

hf download facebook/cotracker --include cotracker2.pth \
  --local-dir "$WORLDAAKIT_MODELS/facebook/cotracker"

hf download Vchitect/VBench-2.0_models \
  --include 'Human_Anatomy/anomaly_detector/*' 'Human_Anatomy/YOLO-World/*xl*.pth' 'Human_Identity/*' \
  --local-dir "$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models"
```

其余权重与 LVIS 标注从官方发布地址下载。Instance LoRA 使用评分环境中的 `gdown`。

```bash
V="$WORLDAAKIT_MODELS/VBench2"
mkdir -p "$V/raft_model" "$V/retinaface" "$V/YOLO-World"

# Diversity：VGG19
curl -fL --retry 3 https://download.pytorch.org/models/vgg19-dcbb9e9d.pth -o "$V/vgg19-dcbb9e9d.pth"

# Multi-View_Consistency：RAFT things
curl -fL --retry 3 https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip -o "$V/raft_model/models.zip"
unzip -o "$V/raft_model/models.zip" 'models/raft-things.pth' -d "$V/raft_model" && rm "$V/raft_model/models.zip"

# Human_Identity：RetinaFace ResNet50
curl -fL --retry 3 \
  https://github.com/ternaus/retinaface/releases/download/0.01/retinaface_resnet50_2020-07-20-f168fae3c.zip \
  -o "$V/retinaface/model.zip"
unzip -p "$V/retinaface/model.zip" retinaface_resnet50_2020-07-20.pth > "$V/retinaface/retinaface_resnet50.pth" \
  && rm "$V/retinaface/model.zip"

# Human_Anatomy：官方源码自带的 LVIS minival 标注与 1,203 类文本
LVIS_URL=https://raw.githubusercontent.com/Vchitect/VBench/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/VBench-2.0/vbench2/third_party/YOLO-World/data
for file in coco/lvis/lvis_v1_minival_inserted_image_name.json texts/lvis_v1_class_texts.json; do
  curl -fL --retry 3 --create-dirs "$LVIS_URL/$file" -o "$V/YOLO-World/data/$file"
done

# Instance_Preservation：官方 LoRA，目录内保留 adapter_config.json
conda run -n worldaakit-vbench2 gdown --folder \
  https://drive.google.com/drive/folders/106rnzZvH-VUKkz8dMPFflD6tqtbSgXwh \
  -O "$V/instance_anomaly_detector/model"
```

## 例子

从 [examples/vbench2/](../../../examples/vbench2/) 选择模型 YAML。以下以 Wan2.2-T2V-A14B 为例，`--test` 覆盖全部 18 维，共生成 37 条视频。

```bash
CONFIG=examples/vbench2/vbench2_wan2.2-a14b.yaml
worldaakit suite plan --config "$CONFIG" --test
worldaakit suite run --config "$CONFIG" --test --preflight
worldaakit suite run --config "$CONFIG" --preflight
```

| 模型 | 普通维度每条 | Diversity 每条 | 每模型全量 |
|---|---:|---:|---:|
| Wan2.2 5B / A14B、Cosmos3 Edge / Nano / Super、MiniMax-H3 | 3 | 20 | 3,860 |
| Seedance 2.5 | 1 | 20 | 1,420 |

复现历史 1/20 采样的本地实验时，在配置副本中设置 `samples_per_prompt: 1` 和独立的 `output_dir`。

API 示例默认每次最多新提交 37 个任务。全量运行可设置 `VBENCH2_API_BUDGET=1420`。Seedance 由服务端选择 seed，密钥配置见 [Seedance 2.5](../models/seedance25.md)。

## 结果

`scorecard.json` 与 `result.json` 包含以下内容：

- 各维度分数（0–1）
- 五个大类分数 `Human_Fidelity_Score`、`Creativity_Score`、`Controllability_Score`、`Commonsense_Score`、`Physics_Score`
- `Total_Score`
