# 安装与环境选择

## 按用途选择

框架要求 Python 3.10 或以上，基础安装包含 `jsonschema`、`PyYAML`、`python-dotenv`、`huggingface-hub`、PyAV 和 Pillow，以及 QA 数据准备和评分所需的 pandas、PyArrow、NumPy、OpenCV（headless）、NetworkX、Matplotlib 和 Requests。
本地模型的依赖由 extra 或独立环境提供，按用途选择：

| 用途 | 安装 | GPU |
|---|---|---|
| 试用、mock、检查配置 | 主环境：`pip install -e .` | 不需要 |
| API 模型评测 | 主环境：`pip install -e .`，按需再加该集成的 extra（如 `[stevo]`） | 不需要 |
| 本地 Hugging Face 模型与裁判 | 主环境：`pip install -e '.[hf]'` | 需要 CUDA |
| 依赖冲突的模型、裁判、评分程序或仿真 | 主环境加[独立环境](environments.md) | 视集成而定 |

没有 GPU 时，支持 API 裁判的 Benchmark 可改用 `openai-chat` 等 API 裁判。
评分器身份随之改变，分数不能直接与官方结果比较。

## 安装主环境

获取代码并进入仓库根目录：

```bash
git clone https://github.com/MassLab-SII/WorldAAKit.git
cd WorldAAKit
```

创建主环境 `worldaakit-core` 并以 editable 方式安装：

```bash
conda create -n worldaakit-core -c conda-forge python=3.10 pip 'ffmpeg=*=gpl_*'
conda activate worldaakit-core
python -m pip install -e .
```

标准 conda 环境自带 `ffmpeg`、`ffprobe` 和 CPU 的 H.264 编码器 `libx264`，不要求 GPU。已有 core 无需重建。如缺这些工具，可执行 `conda install -n worldaakit-core -c conda-forge 'ffmpeg=*=gpl_*'`。单独 `pip install -e .` 可以在已有 Python ≥3.10 环境里安装框架，但不会安装这两个命令行工具。

### 本地 Hugging Face 模型

```bash
python -m pip install -e '.[hf]'
```

`hf` 提供 Torch、Diffusers、Transformers 等标准 Hugging Face 栈，只设兼容下限：Transformers 4.57 起支持 Qwen3-VL。
Linux 上默认的 Torch wheel 自带 CUDA 运行时。驱动不支持时，先从 PyTorch 官方索引安装匹配的版本，再安装 `hf`，
已装的 Torch 会保留：

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # 按驱动替换 cu124
python -m pip install -e '.[hf]'
```

在 Linux + NVIDIA GPU 上运行内置 vLLM 裁判时，按需安装 `vllm` extra，只运行裁判不需要 `hf`。如果同一环境还运行 Diffusers 等生成模型，可一起选择 `.[hf,vllm]`。

```bash
python -m pip install --dry-run -e '.[vllm]'
# 确认不会替换其他模型依赖的 Torch / Transformers 版本后再安装
python -m pip install -e '.[vllm]'
python -m pip check
```

vLLM 的预编译扩展与 PyTorch 和 CUDA 构建绑定。若与必须保留的栈冲突，仅将裁判的 `environment` 指向兼容的独立环境，不要强行升级主环境。
Cosmos3、MiniMax-H3 等需要更新 Diffusers 管线的模型，见[图像与视频生成](generation.md#生成模型)。

## 验证安装

```bash
python -c 'import sys, worldaakit; print(sys.executable); print(worldaakit.__version__)'
python -m worldaakit plan --model mock --benchmark mock
python -m worldaakit run --model mock --benchmark mock --output-dir outputs/install-check
```

最后一条命令应成功，指标为 `exact_match: 1.0`，如何读取结果见[快速开始](quickstart.md)。
`python -m worldaakit` 与 `worldaakit` 是同一入口，可用来确认命令属于哪个解释器。
真实组合用 `worldaakit doctor --model ID --benchmark ID` 或 `worldaakit suite doctor --config X` 检查依赖与资产。

## 独立环境

VILA 裁判、Wan 官方后端、Physics-IQ 评分等与主环境依赖冲突，使用插件声明的独立环境。
环境划分、`environment` 选项与各环境的安装命令见[模型与评分环境](environments.md)。
填写环境名不会自动创建环境或安装依赖：`setup` 可通过 `environment_file` 创建环境，`run` 不安装缺失的推理包。

## 可选依赖

extra 统一用 `python -m pip install -e '.[名称]'` 安装，多个 extra 用逗号分隔：

| extra | 用途 |
|---|---|
| `hf` | 本地 Hugging Face 模型与裁判：Torch、Diffusers、Transformers 等 |
| `vllm` | 本地 vLLM 裁判，如 PhyGround 的 `phyjudge-9b`，不随基础安装启用 |
| `stevo` | StEvo 任务准备 |
| `physics-iq` | Physics-IQ 评分依赖，需要 H.264 编码时改用环境说明中的 conda-forge 环境 |
| `wan` | 内置 Wan 官方后端，装在独立环境，另需兼容的 FlashAttention |
| `dev` | Ruff 代码检查 |
| `test` | Pytest、pytest-xdist 与打包测试依赖 |
| `docs` | MkDocs Material 文档站 |

具体模型与 Benchmark 所需的 GPU、CUDA 与仿真器条件见对应专题手册。

## 数据、权重与密钥

```bash
worldaakit paths data
worldaakit paths models
```

从项目根目录启动时，默认使用 `worldaakit_data/` 存放数据，`worldaakit_models/` 存放模型与评分权重。要长期使用共享盘，将 `.env.example` 复制为 `.env`，再把这两项设为实际目录。
数据来源和具体文件结构见[数据准备](benchmarks/README.md)。

CLI 默认读取**启动时当前目录**的 `.env`，已有环境变量优先。需要指定文件时将全局参数写在子命令之前：

```bash
worldaakit --env-file /secure/worldaakit.env catalog list
```

配置中写 `api_key_env: YOUR_KEY_VARIABLE`，密钥值留在环境变量中。API 配置示例见
[Seedance](models/seedance25.md)和[视觉理解](understanding.md)。

安装完成后，继续[快速开始](quickstart.md)或[第一次真实评测](first-evaluation.md)。
