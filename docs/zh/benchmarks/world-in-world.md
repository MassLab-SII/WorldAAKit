# World-in-World

**T3 交互式世界响应** · `world-in-world-{ar,aeqa,ignav,manipulation}` · 世界模型生成候选未来，Habitat / RLBench 闭环执行 · Qwen2.5-VL-72B 规划与作答

World-in-World 用主动识别、主动问答、图像目标导航和机器人操作四项任务评估世界模型。规划器比较世界模型生成的候选未来，在 Habitat 或 RLBench 中选择并执行动作。每个回合可多次调用世界模型，由该任务的 evaluator 评分。[固定版 solver](https://github.com/ningxinhu52-maker/world-in-world/tree/9d01cb70b519a68e51dde235f269d1e9bda9e671)

从 `WorldAAKit/` 根目录执行以下命令，先完成[公共准备](README.md#公共准备)。

## 简介

World-in-World 是闭环评测：世界模型不直接输出答案或动作，而是在每个决策点生成若干候选未来，规划器比较这些候选并挑一个交给原生 solver 在仿真器里执行，再从执行后的真实观测进入下一轮。因此生成结果只有被 solver 真正用上才会影响指标，“生成得好看但不可执行”会在回合里暴露。

四项子任务共用这套闭环，差别在于观测怎么来、判据怎么定：

| 子任务 | 世界模型接收的条件 | 闭环执行与判据 | 官方回合数 |
|---|---|---|---|
| 主动识别（AR） | 当前视角 + 候选观察动作 | Habitat / MP3D，SAM 2.1 跟踪目标框 | 551 |
| 主动具身问答（A-EQA） | 当前视角 + 候选动作 + 问题 | Habitat / HM3D，OpenEQA 裁判比对参考答案 | 184 |
| 图像目标导航（IGNav） | 当前视角 + 候选动作 + 目标图 | Habitat / HM3D，按距离判是否到达 | 144 |
| 机器人操作（Manipulation） | 当前视角 + 候选末端动作 | RLBench / CoppeliaSim，按 RLBench 判任务成功 | 200 |

四项都允许同一回合内多次调用世界模型，调用次数记在 `world_model_calls`（`core.json` 与 `calls.jsonl`）。本页只说明数据、环境、服务与配置，被测模型的接入方式见[生成模型](../generation.md#生成模型)。

## 入口

| 项目 | 内容 |
|---|---|
| Benchmark ID | `world-in-world-ar`、`world-in-world-aeqa`、`world-in-world-ignav`、`world-in-world-manipulation`（历史桥接入口带 `cosmos-` / `wan-` / `matrix-` 前缀） |
| 协议 | `generation.image_text_to_video`，Matrix 入口用 `generation.camera_to_video`（85 帧相机条件） |
| 默认规划器/回答器 | `Qwen/Qwen2.5-VL-72B-Instruct-AWQ`，vLLM 单卡服务（`--tensor-parallel-size 1`） |
| 默认裁判 | AR 原生 evaluator、A-EQA OpenEQA 裁判（默认 `openai` / `gpt-4o`，可切本地 vLLM）、IGNav 原生距离判据、Manipulation RLBench 成功判据 |
| 固定版源码 | `ningxinhu52-maker/world-in-world@9d01cb70`，由 `suite setup` 准备并打补丁 |

四个子任务的入口与原生指标：

| 子任务 | Benchmark ID | 数据与仿真 | 主要指标 |
|---|---|---|---|
| [主动识别](#ar)（AR） | `world-in-world-ar` | MP3D / Habitat | 识别准确率、轨迹长度 |
| [主动具身问答](#a-eqa)（A-EQA） | `world-in-world-aeqa` | HM3D / Habitat | 问答得分、探索效率 |
| [图像目标导航](#ignav)（官网 ImageNav，框架 IGNav） | `world-in-world-ignav` | HM3D / Habitat | SR、SPL |
| [机器人操作](#manipulation)（Manipulation） | `world-in-world-manipulation` | RLBench / CoppeliaSim | 任务成功率 |

通用入口使用 `generation.image_text_to_video`。带 `wan-`、`cosmos-` 和 `matrix-` 前缀的入口保留历史桥接协议，其中 Matrix 入口使用相机条件。Manipulation 的历史提示词代理通过语言描述传递候选操作。各协议的完整配置见[示例目录](../../../examples/world-in-world/README.md)。

## 数据获取

第一次运行时，先按任务选一条准备路线。作者在 Hugging Face 发布了**回合清单和导航目标图**。例如，AR 清单告诉 solver 从哪个位置出发、要找什么物体，并引用 `2azQ1b91cZZ/2azQ1b91cZZ.glb`。这个文件是 Habitat 渲染房间时读取的三维场景，由 Matterport 单独分发。[Hugging Face 文件清单](https://huggingface.co/datasets/zonszer/WIW_datasets/tree/e5212bc86004a2a97e71a3c96afcb82c6a906ff9/eval_datasets)

| 要测的任务 | 需要申请什么 | 在本页执行的步骤 |
|---|---|---|
| AR 主动识别 | 首次下载 MP3D，需向项目组申请 | 1 → 2（HF）→ 3A（MP3D）→ 4 |
| A-EQA 主动问答、IGNav 图像导航 | 首次下载 HM3D，需在 Matterport 申请访问并创建 API token。两项共用一次申请和下载 | 1 → 2（HF）→ 3B（HM3D）→ 4 |
| Manipulation 机器人操作 | demo 随代码公开，可直接提取 | 1 → 3C（RLBench）→ 4 |
| 全部四项 | 分别取得 MP3D 和 HM3D 访问权限 | 执行全部步骤 |

团队已有授权且覆盖本次使用的场景可以复用。按下方目录放好后，跳过对应下载步骤。

### 1. 设置目录和工具

以下命令面向 Linux / Bash，从 `WorldAAKit/` 根目录执行，并在同一终端保留环境变量。使用 Python 3、Git、curl、tar、unzip 和 rsync。首次使用 Hugging Face 命令行工具时，先执行 `python -m pip install -U huggingface_hub`，用 `hf --help` 确认安装成功。只测 Manipulation 可跳过 HF 工具。

```bash
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WIW_DATA_ROOT="$WORLDAAKIT_DATA/world-in-world"
export WIW_MANIP_DATA_ROOT="$WIW_DATA_ROOT/manipulation"
export WIW_DOWNLOADS="${WIW_DOWNLOADS:-$HOME/.cache/world-in-world-downloads}"
mkdir -p "$WIW_DATA_ROOT" "$WIW_DOWNLOADS"
```

<a id="wiw-data-layout"></a>

默认目录结构如下。回合文件直接引用场景目录里的文件，解压时需保留每个场景的原始目录名。

```text
worldaakit_data/world-in-world/
├── WIW_datasets/eval_datasets/{AR,AEQA,IGNav}/
├── scene_datasets/
│   ├── mp3d/{mp3d.scene_dataset_config.json,<scene>/<scene>.glb,...}
│   └── hm3d/{hm3d_annotated_basis.scene_dataset_config.json,val/<scene>/...}
└── manipulation/<task>/variation<N>/episodes/episode<M>/
    ├── low_dim_obs.pkl
    ├── variation_descriptions.pkl
    └── variation_number.pkl
```

### 2. 下载公开回合清单和目标图

AR、A-EQA 和 IGNav 可直接下载以下四个文件，无需申请 HF 访问权限。保留 gzip 和 zip 格式，IGNav 会在运行目录展开目标图。[WIW_datasets](https://huggingface.co/datasets/zonszer/WIW_datasets/tree/e5212bc86004a2a97e71a3c96afcb82c6a906ff9)

```bash
hf download zonszer/WIW_datasets \
  eval_datasets/AR/episodes_AR.json.gz \
  eval_datasets/AEQA/episodes_AEQA.json.gz \
  eval_datasets/IGNav/episodes_IGNav.json.gz \
  eval_datasets/IGNav/igdataset_goal_imgs.zip \
  --repo-type dataset --revision e5212bc86004a2a97e71a3c96afcb82c6a906ff9 \
  --local-dir "$WIW_DATA_ROOT/WIW_datasets"

# 三份回合清单应能正常解压，IGNav 的目标图压缩包应通过 CRC 检查。
gzip -t "$WIW_DATA_ROOT"/WIW_datasets/eval_datasets/{AR/episodes_AR,AEQA/episodes_AEQA,IGNav/episodes_IGNav}.json.gz
unzip -tq "$WIW_DATA_ROOT/WIW_datasets/eval_datasets/IGNav/igdataset_goal_imgs.zip"
```

### 3A. 申请并下载 MP3D（AR）

1. 在 Matterport3D 项目页的 **Data** 小节下载并签署 **Terms of Use** 表单，使用机构邮箱将签署件发送至 `matterport3d@googlegroups.com`。[MP3D 官方申请说明](https://github.com/niessner/Matterport#data)
2. 收到项目组的下载权限后，按邮件说明取得 `download_mp.py`，保存为 `$WIW_DOWNLOADS/download_mp.py`。等待授权期间可以先下载步骤 2 的公开文件。
3. 运行下面的命令。`--task habitat` 选择 Habitat 格式的场景压缩包。下载器使用独立的 Python 2.7 环境，后续校验继续使用 Python 3。[Habitat 官方下载说明](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset)

```bash
conda create -y -n mp3d-download python=2.7
conda run --no-capture-output -n mp3d-download python "$WIW_DOWNLOADS/download_mp.py" \
  --task habitat -o "$WIW_DOWNLOADS/mp3d-release"
MP3D_ZIP=$(find "$WIW_DOWNLOADS/mp3d-release" -type f -iname '*.zip' -print -quit)
```

已有获授权的 Habitat 压缩包时，直接设置 `MP3D_ZIP=/绝对路径/habitat.zip`，从这里继续。解包后，每个场景目录应有同名的 `.glb`、`.navmesh`、`.house` 与 `_semantic.ply` 文件。

```bash
(
  set -eu
  mkdir -p "$WIW_DOWNLOADS/mp3d-unpacked" "$WIW_DATA_ROOT/scene_datasets/mp3d"
  unzip -n "${MP3D_ZIP:?请指定 Habitat 场景压缩包}" -d "$WIW_DOWNLOADS/mp3d-unpacked"
  # 用 AR 清单中的场景定位解包根目录，兼容压缩包外层带目录的情况。
  glb=$(find "$WIW_DOWNLOADS/mp3d-unpacked" -path '*/2azQ1b91cZZ/2azQ1b91cZZ.glb' -print -quit)
  test -n "$glb"
  rsync -a "$(dirname "$(dirname "$glb")")/" "$WIW_DATA_ROOT/scene_datasets/mp3d/"
  curl -fL --retry 3 https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json \
    -o "$WIW_DATA_ROOT/scene_datasets/mp3d/mp3d.scene_dataset_config.json"
)
```

### 3B. 申请并下载 HM3D val（A-EQA、IGNav）

1. 注册或登录 Matterport 账号，进入 **Settings → Developer Tools**。在 **Habitat - Matterport 3D Research Dataset** 下选择 **Request Access**，填写研究用途并按发布方要求接受使用条款。[HM3D 官方申请入口和流程](https://matterport.com/partners/meta)
2. 获得数据访问权限后，在同一账号的 **Developer Tools** 中生成 API token，保存 **token ID** 和 **token secret**。下载命令提示输入用户名时使用 ID，curl 提示密码时输入 secret。[Developer Tools](https://my.matterport.com/settings/account/devtools) · [Habitat 认证说明](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#downloading-hm3d-with-the-download-utility)
3. 下载并解包下列三个 v0.2 验证集文件：`habitat` 提供渲染网格和导航网格，`semantic-annots` 提供语义标注，`semantic-configs` 提供场景配置。三包合计约 5.3 GB，另需解包空间。两个任务共用这份目录。[HM3D 发布清单](https://github.com/matterport/habitat-matterport-3dresearch)

```bash
(
  set -eu
  read -r -p "Matterport token ID: " token_id
  hm3d="$WIW_DATA_ROOT/scene_datasets/hm3d"
  mkdir -p "$hm3d/val"
  for part in habitat semantic-annots semantic-configs; do
    archive="hm3d-val-${part}-v0.2.tar"
    curl -fL --retry 3 -C - --user "$token_id" \
      "https://api.matterport.com/resources/habitat/$archive" -o "$WIW_DOWNLOADS/$archive"
    tar -tf "$WIW_DOWNLOADS/$archive" > /dev/null
    tar -xf "$WIW_DOWNLOADS/$archive" -C "$hm3d/val"
  done
  cp "$hm3d/val/hm3d_annotated_basis.scene_dataset_config.json" "$hm3d/"
)
```

下载遇到 HTTP 401/403 或 tar 提示文件格式无效时，先核对当前账号的 HM3D 访问权限和 token。若缓存文件是登录页面，移走该文件后重新下载。成功后，`scene_datasets/hm3d/` 下应有 `val/` 和 `hm3d_annotated_basis.scene_dataset_config.json`。

### 3C. 提取公开 RLBench demo（Manipulation）

固定版源码中包含 4 个任务各 50 个回合的 demo。以下命令直接提取预存的观测、variation 描述和编号，适用于四回合示例及完整的 200 回合评测。若已按环境配置检出 `WIW_SRC`，会直接复用已有 Git 对象。[固定版 demo 目录](https://github.com/ningxinhu52-maker/world-in-world/tree/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/world-in-world-manip/data)

```bash
(
  set -euo pipefail
  pin=9d01cb70b519a68e51dde235f269d1e9bda9e671
  repo="${WIW_SRC:-$WIW_DOWNLOADS/wiw-demo.git}"
  if ! git -C "$repo" cat-file -e "$pin^{commit}" 2>/dev/null; then
    repo="$WIW_DOWNLOADS/wiw-demo.git"
    git init --bare -q "$repo"
    git -C "$repo" fetch --depth=1 https://github.com/ningxinhu52-maker/world-in-world.git "$pin"
  fi
  mkdir -p "$WIW_MANIP_DATA_ROOT"
  git -C "$repo" archive "$pin:downstream/world-in-world-manip/data" | tar -x -C "$WIW_MANIP_DATA_ROOT"
)
```

<a id="数据校验"></a>

### 4. 校验所选任务并开始测试

默认校验全部四项。只准备了一个任务时，先执行 `export WIW_TASKS=AR`。只准备了两个 HM3D 任务时执行 `export WIW_TASKS=AEQA,IGNav`。运行全量检查前可用 `unset WIW_TASKS` 恢复默认值。

```bash
python - <<'PYTHON'
import gzip, json, os, zipfile
from pathlib import Path

root = Path(os.environ["WIW_DATA_ROOT"])
episodes = root / "WIW_datasets/eval_datasets"
counts = {"AR": 551, "AEQA": 184, "IGNav": 144, "Manipulation": 200}
tasks = [t.strip() for t in os.environ.get("WIW_TASKS", ",".join(counts)).split(",")]
if not set(tasks) <= counts.keys():
    raise ValueError(f"WIW_TASKS 可选值为 {', '.join(counts)}")

def require(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path

for task in tasks:
    if task == "Manipulation":
        demos = Path(os.environ["WIW_MANIP_DATA_ROOT"])
        for name in ("push_buttons", "slide_block_to_color_target", "insert_onto_square_peg", "stack_cups"):
            files = list((demos / name).glob("variation*/episodes/episode*/low_dim_obs.pkl"))
            assert len(files) == 50, (name, len(files), 50)
            for obs in files:
                require(obs)
                require(obs.with_name("variation_number.pkl"))
                require(obs.with_name("variation_descriptions.pkl"))
        print(task, 200)
        continue

    config = ("mp3d/mp3d" if task == "AR" else "hm3d/hm3d_annotated_basis") + ".scene_dataset_config.json"
    json.loads(require(root / "scene_datasets" / config).read_text())
    with gzip.open(require(episodes / task / f"episodes_{task}.json.gz"), "rt") as f:
        data = json.load(f)
    if task == "IGNav":
        rows = data["data"]
        with zipfile.ZipFile(require(episodes / task / "igdataset_goal_imgs.zip")) as goals:
            assert goals.testzip() is None, "目标图 zip 校验失败"
            for row in rows:
                assert goals.getinfo(row["goal_image_relpath"]).file_size > 0
    else:
        rows = data["episodes"] if task == "AR" else data
    assert len(rows) == counts[task], (task, len(rows), counts[task])
    for row in rows:
        if task == "IGNav":
            scene = root / "scene_datasets/hm3d/val" / row["scene_relpath"]
        else:
            scene = root / Path(row["scene_id"]).relative_to("data")
        require(scene)
        require(scene.with_suffix(".navmesh"))
        if task == "AR":
            require(scene.with_suffix(".house"))
            require(scene.with_name(scene.stem + "_semantic.ply"))
    print(task, len(rows))
PYTHON
```

全量成功时依次输出 `AR 551`、`AEQA 184`、`IGNav 144`、`Manipulation 200`。单任务成功时只输出对应一行。接下来按[环境配置](#环境配置)安装该任务的 solver 和服务，选定任务小节中的 YAML，再按[运行与结果](#运行与结果)启动评测。

## 环境配置

### 主环境自检

主环境负责传递图像和解码世界模型返回的视频。它使用 NumPy、Pillow，以及 OpenCV 或 PyAV。先在现有环境检查依赖，成功后直接配置所选任务的 solver。

```bash
conda activate worldaakit-core
python - <<'PYTHON'
from importlib.util import find_spec
import numpy as np
import PIL
from PIL import Image
decoder = "cv2" if find_spec("cv2") else "av"
module = __import__(decoder)
image = Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8))
assert np.asarray(image.resize((32, 24))).shape == (24, 32, 3)
print("NumPy", np.__version__, "Pillow", PIL.__version__, decoder, module.__version__)
PYTHON
```

### 准备固定版源码

在 Linux x86_64 仿真节点，从 WorldAAKit 根目录开始。AR、A-EQA 和 IGNav 只需配置 Habitat，Manipulation 只需配置 RLBench。已有对应环境可直接执行该节末尾的自检。保留安装时使用的源码目录，editable 安装会引用它。

```bash
export WIW_KIT="$PWD"
export WIW_SRC="${WIW_SRC:-$HOME/world-in-world-native}"
if [ ! -d "$WIW_SRC/.git" ]; then
  git clone https://github.com/ningxinhu52-maker/world-in-world.git "$WIW_SRC"
  git -C "$WIW_SRC" checkout --detach 9d01cb70b519a68e51dde235f269d1e9bda9e671
fi
test "$(git -C "$WIW_SRC" rev-parse HEAD)" = 9d01cb70b519a68e51dde235f269d1e9bda9e671
```

这个 checkout 提供安装所需的 OpenEQA、AMSolver 和 PyRep 源码。实际评测时，`worldaakit suite setup` 会为运行目录准备带 WorldAAKit 补丁的固定版 solver。[上游安装说明](https://github.com/World-In-World/world-in-world/blob/main/docs/01_setup_env.md)

### Habitat（AR、A-EQA、IGNav）

在支持 EGL 的 NVIDIA 节点安装带 Bullet 的 headless Habitat-Sim 0.2.5。以下命令使用 Python 3.9、CUDA 12.1 版 PyTorch 和指定提交的 Habitat-Lab / Habitat-Baselines。这里的 NumPy 1.26.4 来自该提交的 Habitat-Lab 包依赖。[Habitat-Lab 依赖](https://github.com/facebookresearch/habitat-lab/blob/094d6be2f9d057e4781a68ae792132895fd4d3d0/habitat-lab/requirements.txt)

```bash
export WIW_HABITAT_ENV=worldaakit-world-in-world
conda create -y -n "$WIW_HABITAT_ENV" --override-channels -c aihabitat -c conda-forge \
  python=3.9 pip 'habitat-sim=0.2.5=py3.9_headless_bullet*' headless withbullet numpy=1.26.4
conda activate "$WIW_HABITAT_ENV"
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121

export WIW_HABITAT_SOURCE_ROOT="$WIW_SRC/src/habitat-lab"
mkdir -p "$WIW_SRC/src"
git clone https://github.com/facebookresearch/habitat-lab.git "$WIW_HABITAT_SOURCE_ROOT"
git -C "$WIW_HABITAT_SOURCE_ROOT" checkout --detach 094d6be2f9d057e4781a68ae792132895fd4d3d0
python -m pip install 'numpy==1.26.4' 'opencv-python==4.11.0.86' \
  -e "$WIW_HABITAT_SOURCE_ROOT/habitat-lab" -e "$WIW_HABITAT_SOURCE_ROOT/habitat-baselines" \
  -e "$WIW_SRC/subtrees/open-eqa" 'imageio[ffmpeg]' exceptiongroup 'pydantic>=2.7,<3' \
  pandas==2.2.3 jaxtyping==0.2.36 tiktoken==0.9.0 anthropic==0.49.0 json-repair \
  tabulate==0.9.0 tenacity==9.0.0 pyequilib==0.5.8 open3d==0.18.0 openai gdown
(cd "$WIW_SRC" && python -c 'import habitat_sim, habitat, habitat_baselines, openeqa; from downstream import solver_AR, solver_AEQA, solver_IGNav')
```

在 YAML 中用 `benchmark.options.environment` 选择该环境。若使用独立的 Habitat-Lab 源码目录，`habitat_source_root` 指向包含 `habitat-lab/` 与 `habitat-baselines/` 的父目录。WorldAAKit 的补丁已将 A-EQA 的立方体面尺寸对齐到 256 像素，保留上述 Habitat-Baselines 源码的默认尺寸。

### RLBench（Manipulation）

本节配置示例使用的 `vlm-igenex` 路线。它加载 WiW 仓库中的 AMSolver 任务与固定版 PyRep，仿真器使用 CoppeliaSim 4.1.0。选择与主机兼容的 Linux 环境，以下归档为上游使用的 Ubuntu 20.04 构建。节点需要 C/C++ 编译工具、OpenGL 和可用的 X display。

```bash
export WIW_MANIP_ENV=worldaakit-world-in-world-manip
conda create -y -n "$WIW_MANIP_ENV" python=3.9 pip
conda activate "$WIW_MANIP_ENV"
python -m pip install setuptools==75.6.0 wheel
python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu121

export WIW_MANIP_SRC="$WIW_SRC/downstream/world-in-world-manip"
git -C "$WIW_SRC" submodule update --init downstream/world-in-world-manip/wiw_manip/envs/PyRep
SIM_NAME=CoppeliaSim_Pro_V4_1_0_Ubuntu20_04
mkdir -p "$WIW_SRC/simulators"
curl -fL --retry 3 "https://downloads.coppeliarobotics.com/V4_1_0/$SIM_NAME.tar.xz" \
  -o "$WIW_SRC/simulators/$SIM_NAME.tar.xz"
tar -xf "$WIW_SRC/simulators/$SIM_NAME.tar.xz" -C "$WIW_SRC/simulators"
export WIW_COPPELIASIM_ROOT="$WIW_SRC/simulators/$SIM_NAME"
export COPPELIASIM_ROOT="$WIW_COPPELIASIM_ROOT"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"

NATIVE_ENVS="$WIW_MANIP_SRC/wiw_manip/envs"
python -m pip install 'numpy==1.26.4' -r "$NATIVE_ENVS/PyRep/requirements.txt"
python -m pip install --no-build-isolation -e "$NATIVE_ENVS/PyRep"
cp "$NATIVE_ENVS/simAddOnScript_PyRep.lua" "$COPPELIASIM_ROOT/"
# Ultralytics 依赖 opencv-python。两个 wheel 提供同一个 cv2，在此环境只安装这一种。
sed '/^opencv-python-headless/d' "$NATIVE_ENVS/requirements.txt" > "$CONDA_PREFIX/wiw-amsolver-requirements.txt"
python -m pip install 'opencv-python==4.11.0.86' \
  -r "$CONDA_PREFIX/wiw-amsolver-requirements.txt" -r "$WIW_MANIP_SRC/requirements.txt"
python -m pip install --no-build-isolation -e "$NATIVE_ENVS"
python -c 'from pyrep import PyRep; import amsolver, hydra, gymnasium, torch, cv2, openai'
```

将 `WIW_MANIP_DATA_ROOT` 指向包含 `push_buttons/` 等任务文件夹的目录。示例通过 `simulator_root` 把 `WIW_COPPELIASIM_ROOT` 传给子进程。Cosmos 操作示例使用 X display `:99`。在仿真节点运行下方检查。如果节点没有显示服务且支持虚拟显示，可先在独立终端运行 `Xvfb :99 -screen 0 1280x1024x24 +extension GLX`。场景渲染还需该 display 提供可用的 OpenGL 上下文。

```bash
export WIW_MANIP_DATA_ROOT="$WORLDAAKIT_DATA/world-in-world/manipulation"
test -s "$WIW_MANIP_DATA_ROOT/push_buttons/variation0/episodes/episode0/low_dim_obs.pkl"
DISPLAY=:99 glxinfo -B
```

完成相应环境的自检后，在同一终端切回控制环境并选择后文的任务配置。所有 `worldaakit suite` 命令从 WorldAAKit 根目录执行。

```bash
conda activate worldaakit-core
cd "$WIW_KIT"
```

## 模型与服务

### 被测世界模型

AR 与 A-EQA 的单回合 Edge 示例的被测模型是 `cosmos3-edge`（`i2v` 端点）。先按[Edge 基础权重](README.md#edge-基础权重)下载 `nvidia/Cosmos3-Edge`，再按[Edge 生成环境](README.md#edge-生成环境)创建 `worldaakit-cosmos3`。示例 YAML 的模型 `environment` 默认取该环境，可用 `COSMOS_ENV` 覆盖。在 YAML 中用 `models[].options.gpus` 指定模型用卡，默认为 `[0]`。

### 规划器与回答器

vLLM 在独立服务环境运行，安装步骤见 [Edge chat 服务环境](README.md#edge-chat-服务环境)。固定版上游脚本 `downstream/scripts/vllm_dsai.sh` 设置上下文 16384、每次请求最多 48 张图。

默认规划器和回答器使用 Qwen2.5-VL-72B-Instruct-AWQ。权重量化后约 40 GB，单卡即可承载，固定用 `--tensor-parallel-size 1`，不要沿用把 0-3 号卡都给它、再设 TP=4 的旧写法。

整机 GPU 按三类划分，互不重叠：**benchmark（Habitat 仿真与 SAM 2 检测同卡）1 张、VLM 服务 1 张，其余全部给生成模型。**

| 作业卡数 | 生成模型（`WIW_MODEL_GPUS`） | benchmark（`WIW_SIM_GPU`） | VLM 服务（`CUDA_VISIBLE_DEVICES`） |
|---|---|---|---|
| 8 | `0-5` | `6` | `7` |
| 4 | `0-1` | `2` | `3` |

```bash
hf download Qwen/Qwen2.5-VL-72B-Instruct-AWQ \
  --local-dir "$WORLDAAKIT_MODELS/Qwen/Qwen2.5-VL-72B-Instruct-AWQ"

conda activate worldaakit-edge-service
CUDA_VISIBLE_DEVICES=7 vllm serve \
  "$WORLDAAKIT_MODELS/Qwen/Qwen2.5-VL-72B-Instruct-AWQ" \
  --served-model-name Qwen/Qwen2.5-VL-72B-Instruct-AWQ \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --quantization awq_marlin --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 48}'
```

显存不足时才把 VLM 拆到 2 张卡，并相应减少生成模型的卡数。benchmark 卡始终独占。

### 检测服务

solver 通过 TCP 连接 World-in-World 的 worker manager。按要运行的任务启动对应服务。两个服务可以共用一份 SAM 2.1 权重。[固定版 worker 配置](https://github.com/ningxinhu52-maker/world-in-world/blob/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/utils/workers_cfg.py)

| 任务 | `--worker_type` | 检测模型 | solver 侧地址变量 | 示例端口 |
|---|---|---|---|---|
| AR | `sam2` | SAM 2.1 Hiera Base+，根据初始框跟踪目标 | `WIW_SAM2_HOST` | 6001 |
| A-EQA | `gd_sam2` | YOLO-World X 按类别检测物体，再用 SAM 2.1 分割与跟踪 | `WIW_GROUNDING_SAM2_HOST` | 6002 |

**准备检测环境。** 在有 NVIDIA GPU 的 Linux 节点执行一次。先在检测节点完成上方的「准备固定版源码」，再为检测进程单独安装 Python 3.10 和 CUDA 12.4 版 PyTorch。[上游环境说明](https://github.com/World-In-World/world-in-world/blob/main/docs/01_setup_env.md#environment-for-sam2--grounding-sam2-deployment) · [固定版依赖清单](https://github.com/ningxinhu52-maker/world-in-world/blob/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/api_models/env_config/sam2.txt)

```bash
export WIW_SRC="${WIW_SRC:-$HOME/world-in-world-native}"
conda create -y -n wiw-repro-sam2 python=3.10 pip
conda activate wiw-repro-sam2
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install wheel packaging
cd "$WIW_SRC"
python -m pip install --no-build-isolation -r downstream/api_models/env_config/sam2.txt
```

**下载权重。** 先将 `WORLDAAKIT_MODELS` 设为模型目录的绝对路径。两项任务都需要第一份权重。仅运行 AR 时可以跳过第二段。[SAM 2.1 官方权重](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh) · [Ultralytics 权重发布](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

```bash
export WIW_SAM2_ROOT="${WORLDAAKIT_MODELS:?请设置模型目录}/world-in-world"
mkdir -p "$WIW_SAM2_ROOT/checkpoints"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o "$WIW_SAM2_ROOT/checkpoints/sam2.1_hiera_base_plus.pt"
```

```bash
# A-EQA 还需要 YOLO-World 和用于编码类别名称的 CLIP ViT-B/32
export WIW_YOLO_WORLD_PATH="$WIW_SAM2_ROOT/yolov8x-world.pt"
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-world.pt \
  -o "$WIW_YOLO_WORLD_PATH"
python -c 'import clip; clip.load("ViT-B/32", device="cpu")'
```

**启动服务。** 每个任务在独立终端运行下面这段命令并保持进程运行。设置 `TASK=ar` 或 `TASK=aeqa`，按节点分配调整 GPU 编号。从固定版源码根目录启动，使 A-EQA 能读取仓库内的 ScanNet200 类别表。

```bash
conda activate wiw-repro-sam2
cd "${WIW_SRC:-$HOME/world-in-world-native}"
export WIW_PLATFORM=Repro WIW_SAM2_PYTHON="$CONDA_PREFIX/bin/python"
export WIW_SAM2_ROOT="${WORLDAAKIT_MODELS:?请设置模型目录}/world-in-world"
export WIW_YOLO_WORLD_PATH="$WIW_SAM2_ROOT/yolov8x-world.pt"
export CUDA_VISIBLE_DEVICES=6   # 与 Habitat 仿真同卡；独立检测节点填 0
TASK=ar                        # A-EQA 改为 aeqa
case "$TASK" in
  ar)   worker=sam2;    port=6001 ;;
  aeqa) worker=gd_sam2; port=6002 ;;
esac
PYTHONPATH="$PWD" python -u downstream/utils/worker_manager.py \
  --worker_type "$worker" --num_workers 1 --exp_id "detect-$TASK" \
  --host 127.0.0.1 --port "$port"
```

**确认就绪。** AR 的 worker 日志应出现 `Initialized SAM2VideoPredictor`，A-EQA 应出现 `Initialized GroundingSAM2`。若 manager 已监听但模型初始化失败，在服务节点的 `$WIW_SRC/downstream/logs/detect-ar/sam2_worker/` 或 `detect-aeqa/grounding_sam2_worker/` 下检查对应 worker 日志。

在 **solver 节点**按下方任务小节导出地址，再执行对应的端口检查。跨节点运行时，让 manager 的 `--host` 绑定可达的集群内网地址，把同一地址填入 solver 的 `host:port`，并确保两端能按相同路径读写回合产物。端口连通后，用任务示例的 `limit: 1` 验证一次实际检测调用。

```bash
# AR
nc -vz "${WIW_SAM2_HOST%:*}" "${WIW_SAM2_HOST##*:}"
# A-EQA
nc -vz "${WIW_GROUNDING_SAM2_HOST%:*}" "${WIW_GROUNDING_SAM2_HOST##*:}"
```

## 评分权重

评测会同时用到规划器、被测世界模型和检测权重，各资产的位置如下。

| 资产 | 角色 | 配置位置 | 示例位置（`$WORLDAAKIT_MODELS/` 下） |
|---|---|---|---|
| Qwen2.5-VL-72B-Instruct-AWQ | 规划器与回答器 | `vllm_hosts` / `WIW_VLLM_HOST` | `Qwen/Qwen2.5-VL-72B-Instruct-AWQ` |
| Cosmos3-Super I2V | 四个主示例的被测世界模型 | `WIW_COSMOS_CHECKPOINT`、`WIW_COSMOS_ENV`、`WIW_MODEL_GPUS` | 自备 |
| Cosmos3-Edge | `*-cosmos3-edge.yaml` 的被测世界模型 | `models[].options.checkpoint`、`models[].options.gpus` | `nvidia/Cosmos3-Edge` |
| SAM 2.1 Hiera Base+ | AR 目标跟踪、A-EQA 分割 | `WIW_SAM2_ROOT`（传给 worker 的 `--ckpt_path`） | `world-in-world/checkpoints/sam2.1_hiera_base_plus.pt` |
| YOLO-World X | A-EQA 类别检测 | `WIW_YOLO_WORLD_PATH` | `world-in-world/yolov8x-world.pt` |
| CLIP ViT-B/32 | A-EQA 类别名编码 | 运行时缓存 | 首次 `clip.load` 时下载 |

Cosmos3-Edge 的权重来自公共 HF snapshot，与[公共准备](README.md#edge-基础权重)同一份：

```bash
hf download nvidia/Cosmos3-Edge --local-dir "$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge"
```

Cosmos3-Super I2V 权重由使用者自备，示例不会下载。SAM 2.1 与 YOLO-World 的下载命令见上文[检测服务](#检测服务)。

## 例子

示例配置位于 [`examples/world-in-world/`](../../../examples/world-in-world/)。YAML 中的相对路径相对于配置文件所在目录，GPU 与端口全部通过 `${WIW_*}` 占位符由环境注入，配置里不写死卡号。

### 四任务同一模型

`ar.yaml`、`aeqa.yaml`、`ignav.yaml`、`manipulation.yaml` 绑定同一个 `cosmos3-super-image2video`，推理参数逐字相同（81 帧、832×480、10 步、guidance 6.0、shift 5.0、seed 42），差别只在 benchmark 选项。

| 配置 | 任务 | 规模 | 额外必填 |
|---|---|---|---|
| [ar.yaml](../../../examples/world-in-world/ar.yaml) | AR | 4 回合（`limit: 4`） | `WIW_SAM2_HOST` |
| [aeqa.yaml](../../../examples/world-in-world/aeqa.yaml) | A-EQA | 4 回合（`limit: 4`） | `WIW_GROUNDING_SAM2_HOST`、`WIW_JUDGE_HOST` |
| [ignav.yaml](../../../examples/world-in-world/ignav.yaml) | IGNav | 4 回合（`limit: 4`） | — |
| [manipulation.yaml](../../../examples/world-in-world/manipulation.yaml) | Manipulation | 4 个 variation/episode 对 | `WIW_MANIP_*`、`WIW_COPPELIASIM_ROOT` |

四者共同必填 `WIW_OUTPUT_ROOT`、`WIW_DATA_ROOT`、`WIW_COSMOS_CHECKPOINT`、`WIW_COSMOS_ENV`、`WIW_MODEL_GPUS`、`WIW_VLLM_HOST`。AR、A-EQA、IGNav 另外需要 `WIW_HABITAT_ENV`、`WIW_HABITAT_SOURCE_ROOT`、`WIW_SIM_GPU`。

### 其他模型绑定

| 模型 | 配置 | 覆盖任务 | 规模与用途 |
|---|---|---|---|
| Cosmos3-Edge（`cosmos3-edge`） | `ar-cosmos3-edge.yaml`、`aeqa-cosmos3-edge.yaml` | AR、A-EQA | 1 回合，小模型快速验链路 |
| Matrix-Game 3.5（`matrix-game-3.5-base`） | `matrix-{ar,aeqa,ignav,manipulation}.yaml` | 四任务 | 4 回合，85 帧相机条件 |
| Wan2.2 TI2V-5B 官方（`wan2.2-ti2v-5b-official/i2v`） | `wan-{ar,aeqa,ignav}.yaml` | AR、A-EQA、IGNav | 4 回合子集 |
| Wan2.2-I2V-A14B（`wan2.2-i2v-a14b-official`） | `wan-a14b-{ar,aeqa,ignav}.yaml` | AR、A-EQA、IGNav | 4 回合子集 |
| Wan2.2-I2V-A14B 单回合 | `wan-a14b-{ar,aeqa,ignav}-smoke.yaml`、`wan-a14b-manipulation.yaml` | 四任务 | 1 回合，只验适配器→桥接→solver→evaluator |
| MiniMax-H3（`minimax-h3`） | `minimax-h3-{ar,aeqa,ignav}.yaml` | AR、A-EQA、IGNav | 2 回合（`limit: 2`） |

这些配置绑定历史桥接协议，变量不同：Matrix 需要 `WIW_MATRIX_*`，Wan TI2V 需要 `WIW_WAN_*`，A14B 需要 `WIW_WAN_A14B_*`。其中一个例外：`wan-a14b-ar-smoke.yaml` 用的是 `WIW_WAN22_*`，照抄环境块时注意。各配置的完整说明见[示例目录](../../../examples/world-in-world/README.md)。

### 批量脚本

| 脚本 | 覆盖 | 说明 |
|---|---|---|
| `run.sh` | 四个 Cosmos3-Super 配置 | 默认只 `plan`，不加载模型、不占 GPU |
| `matrix-run.sh` | 三个 Matrix 配置 | 同上 |
| `wan-run.sh` | 三个 Wan TI2V 配置 | 同上 |
| `smoke-run.sh` | 四个 Wan A14B 单回合配置 | 同上 |

每个脚本按 `plan` → `setup` → `doctor` → `run` 逐级推进，例如 `bash examples/world-in-world/run.sh ar plan`。

## AR

主动识别有 551 个 MP3D 回合。规划器选择观察动作，利用后续视角识别目标物体。所需数据为 `eval_datasets/AR/episodes_AR.json.gz` 和 `scene_datasets/mp3d/`。

通过 `sam2_host` 配置 SAM2 识别服务，`WIW_HABITAT_GPU` 指定仿真卡，`models[].options.gpus` 指定被测模型卡。下方配置是 Cosmos3-Edge 单回合 smoke。要跑四回合的 Cosmos3-Super 版本，把 `CONFIG` 换成 [`ar.yaml`](../../../examples/world-in-world/ar.yaml) 并按[例子](#例子)补 `WIW_COSMOS_*` 与 `WIW_OUTPUT_ROOT`。[示例 YAML](../../../examples/world-in-world/ar-cosmos3-edge.yaml)

```bash
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_VLLM_HOST=127.0.0.1:8000 WIW_SAM2_HOST=127.0.0.1:6001
export WIW_HABITAT_GPU=6   # 4 卡节点改为 2，模型仍用 0 号卡
CONFIG=examples/world-in-world/ar-cosmos3-edge.yaml
```

`total_size` 是完成的回合数，`correct` 是正确识别的回合数。`accuracy` 和 `mean_traj_len` 取自原生 evaluator，`coverage` 为完成回合数除以 551。

## A-EQA

主动具身问答有 184 个 HM3D 回合。规划器带着问题探索场景，回答器产生自由文本，OpenEQA 裁判将其与参考答案比较。所需数据为 `eval_datasets/AEQA/episodes_AEQA.json.gz` 和 `scene_datasets/hm3d/`。

通过 `grounding_sam2_host` 配置 Grounding SAM2。默认 `evaluator_service` 为 `openai`，`evaluator_model` 为 `gpt-4o`，凭据从 `OPENAI_API_KEY` 读取。可通过 `evaluator_api_key_env` 换用其他凭据变量，或配置 `evaluator_service`、`evaluator_host` 和 `evaluator_model` 切换评分服务。下方配置是 Cosmos3-Edge 单回合 smoke。要跑四回合的 Cosmos3-Super 版本，改用 [`aeqa.yaml`](../../../examples/world-in-world/aeqa.yaml)，它额外需要 `WIW_JUDGE_HOST`。[示例 YAML](../../../examples/world-in-world/aeqa-cosmos3-edge.yaml)

```bash
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_VLLM_HOST=127.0.0.1:8000 WIW_GROUNDING_SAM2_HOST=127.0.0.1:6002
export WIW_HABITAT_GPU=6   # 4 卡节点改为 2，模型仍用 0 号卡
: "${OPENAI_API_KEY:?请先设置 A-EQA 裁判服务密钥}"
CONFIG=examples/world-in-world/aeqa-cosmos3-edge.yaml
```

`total_size` 和 `valid_size` 分别是回合数和有效判分数。`valid_score` 与 `mean_score` 取自原生 evaluator，`mean_traj_len` 和 `mean_efficiency` 描述探索代价。`coverage` 为完成回合数除以 184。比较结果时核对裁判服务和模型。

## IGNav

图像目标导航要求智能体根据目标图像到达对应位置。所需数据为 `eval_datasets/IGNav/episodes_IGNav.json.gz`、`eval_datasets/IGNav/igdataset_goal_imgs.zip` 和 HM3D 验证场景。结果包含成功率（`sr`）、按路径长度加权的成功率（`spl`）和平均轨迹长度（`mean_traj_len`）。[导航配置](../../../examples/world-in-world/ignav.yaml)

IGNav 的配置没有给默认值，下列变量缺一个 `suite plan` 就会报错。IGNav 不经过检测服务，不需要 `WIW_SAM2_HOST`。`WIW_SIM_GPU` 与生成模型、VLM 分卡。

```bash
export WIW_OUTPUT_ROOT=/绝对路径/worldaakit-results
export WIW_DATA_ROOT=/绝对路径/world-in-world/data
export WIW_COSMOS_CHECKPOINT=/绝对路径/Cosmos3-Super-Image2Video
export WIW_COSMOS_ENV=worldaakit-cosmos3
export WIW_MODEL_GPUS=0
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_HABITAT_SOURCE_ROOT=/绝对路径/world-in-world-native/src/habitat-lab
export WIW_SIM_GPU=6
export WIW_VLLM_HOST=127.0.0.1:8000
CONFIG=examples/world-in-world/ignav.yaml
```

## Manipulation

机器人操作在 RLBench 中执行并判断任务是否成功。通过 `manip_data` 指定 demo 路径、`simulator_root` 指定模拟器目录、`eval_sets` 选择任务。首条推按钮 demo 需要 `push_buttons/variation0/episodes/episode0/` 下的 `low_dim_obs.pkl` 及其余 demo 文件。结果包含 `success_rate` 和 `avg_planner_steps`。[操作配置](../../../examples/world-in-world/manipulation.yaml)

示例固定 `solver_env: vlm-igenex` 与 `wm_condition_mode: zero_shot_text`，只支持文本条件的 prompt proxy，不是 action-conditioned 预测。渲染需要可用的 X display，Cosmos 示例固定用 `:99`。没有显示服务的节点先用 `Xvfb :99 -screen 0 1280x1024x24 +extension GLX` 起一个。

```bash
export WIW_OUTPUT_ROOT=/绝对路径/worldaakit-results
export WIW_DATA_ROOT=/绝对路径/world-in-world/data
export WIW_MANIP_DATA_ROOT="$WIW_DATA_ROOT/manipulation"
export WIW_COSMOS_CHECKPOINT=/绝对路径/Cosmos3-Super-Image2Video
export WIW_COSMOS_ENV=worldaakit-cosmos3
export WIW_MODEL_GPUS=0
export WIW_MANIP_ENV=worldaakit-world-in-world-manip
export WIW_COPPELIASIM_ROOT=/绝对路径/CoppeliaSim_Pro_V4_1_0_Ubuntu20_04
export WIW_VLLM_HOST=127.0.0.1:8000
export DISPLAY=:99
CONFIG=examples/world-in-world/manipulation.yaml
```

## 运行与结果

选择任务的 YAML 并将路径赋给 `CONFIG`。如使用远程服务，将示例地址替换为实际的 `host:port`。在 WorldAAKit 主环境执行以下命令。

```bash
worldaakit suite plan --config "$CONFIG"
worldaakit suite setup --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

AR 和 A-EQA 示例中的 `limit: 1` 运行一个回合，结果标记为 `diagnostic`。移除 `limit` 可运行完整回合集。`result.json` 记录指标、回合清单、评分器信息和世界模型调用次数。

### 完整任务选项

| 选项 | 适用任务 | 说明 |
|---|---|---|
| `environment`、`gpu`、`workers` | 全部 | 官方原生 Python 3.9 环境解释器（无需安装 WorldAAKit）、仿真 GPU、solver 并行进程数 |
| `vllm_hosts`、`planner_model` | 全部 | 服务地址与规划器模型名 |
| `answerer_model` | AR、IGNav、A-EQA | 回答器模型名 |
| `limit` | AR、IGNav、A-EQA | 只跑前 N 个回合（`--episode_index_last`），结果标为 `diagnostic` |
| `frame_size`、`solver_args` | 全部 | 返回给 solver 的帧尺寸（默认 `480×480`）、透传给 solver 的额外参数 |
| `sam2_host` | AR | SAM2 服务地址 |
| `eval_model`、`grounding_sam2_host` | A-EQA | 回合内自评模型、Grounding-SAM2 服务地址 |
| `evaluator_model`、`evaluator_service`、`evaluator_host`、`evaluator_api_key_env` | A-EQA | 官方 LLM 判分：`openai`（默认，凭据来自 `OPENAI_API_KEY`）或 `vllm` / `sglang` |
| `eval_sets`、`selected_episodes` | Manipulation | RLBench 任务列表及可选回合清单 `{task: [[variation, episode], ...]}` |
| `manip_data`、`simulator_root` | Manipulation | 任务数据根目录与 CoppeliaSim 目录 |
| `solver_env`、`manip_backend` | Manipulation | `*-igenex` 配置与 `rlbench` 后端 |
| `solver_timeout_seconds`、`evaluator_timeout_seconds` | 全部 | 两个子进程各自的超时限制 |

### 接入机制与限制

- **解耦架构**：WorldAAKit 控制端、BenchmarkAdapter 和世界模型桥接（`bridge.py`）运行在主环境（Python ≥3.10）。官方 solver、仿真器与 evaluator 通过独立原生 Python 3.9 环境运行，无需在仿真环境中安装 WorldAAKit。任何实现 `generation.image_text_to_video`（或相机条件协议）的世界模型都可直接绑定，模型侧不包含任务逻辑。
- **元数据与可比性**：结果元数据记录 `world_model`（ID/版本/权重）、`world_model_calls`、`frame_size`、`generation_parameters`、`instruments` 与 evaluator 身份。更改其中任意一项（尤其是 `frame_size` 或 A-EQA 裁判服务）均构成新的实验口径。
- **Manipulation 范围**：当前仅支持文本条件 `*-igenex`（以及 Cosmos3 文本代理 `PROMPT_CONDITIONED_PROXY`），动作条件世界模型（`wm_condition_mode: action`）尚未接入。

### 指标

每个运行单元的 `scorecard.json` 与 `result.json` 在 `metrics` 下记录以下指标。

| 指标 | 任务 | 范围 | 计算方式 |
|---|---|---|---|
| `total_size` | 四项 | 0–官方回合数 | 实际完成的回合数 |
| `coverage` | 四项 | 0–1 | `total_size / official_episodes`，分母为 551 / 184 / 144 / 200 |
| `correct`、`accuracy` | AR | 计数、0–1 | 正确识别的回合数及其占比，取自原生 evaluator |
| `mean_traj_len` | AR、A-EQA、IGNav | ≥0 | 每回合执行步数的均值 |
| `valid_size` | A-EQA | 0–184 | 裁判给出有效判分的回合数 |
| `valid_score`、`mean_score` | A-EQA | 0–1，由裁判定 | 有效回合的得分及其均值，取自原生 evaluator |
| `mean_efficiency` | A-EQA | ≥0 | 每回合问答效率的均值 |
| `sr`、`spl` | IGNav | 0–1 | 成功率，以及按最短路径加权的成功率 |
| `total_num_tasks`、`num_success`、`success_rate` | Manipulation | 计数、0–1 | 成功任务数及其占已跑任务的比例 |
| `avg_planner_steps` | Manipulation | ≥0 | 每个任务的规划步数均值 |

`result.json` 的 `claim_level` 区分两种结果：未跑满官方回合的子集记为 `diagnostic`，只有移除 `limit` 并跑满官方回合数后才记为 `reproduction`。子集结果不能与榜单直接比较。A-EQA 的分数随裁判服务与模型变化，本地 vLLM 判分不等同于官方 GPT-4o 分数。
