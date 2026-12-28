# World-in-World

**T3 Interactive World Response** · `world-in-world-{ar,aeqa,ignav,manipulation}` · World model generates candidate futures, closed-loop execution in Habitat / RLBench · Qwen2.5-VL-72B planning and answering

World-in-World evaluates world models across four embodied tasks: Active Recognition, Active Embodied QA, Image-Goal Navigation, and Robotic Manipulation. A planner compares candidate futures imagined by the world model and selects actions to execute in Habitat or RLBench. Each episode may invoke the world model multiple times, and the task's native evaluator scores the rollout. [Pinned solver](https://github.com/ningxinhu52-maker/world-in-world/tree/9d01cb70b519a68e51dde235f269d1e9bda9e671)

Run the commands below from the `WorldAAKit/` root directory after completing the [common setup](README.md#common-setup).

## Overview

World-in-World is a closed-loop benchmark: instead of outputting answers or actions directly, the world model rolls out multiple candidate futures at each decision point. The planner compares these candidates, picks one for the native solver to execute in the simulator, and continues from the simulator's real post-execution observation. Consequently, generated videos affect metrics only insofar as they guide solver decisions—visually plausible but non-actionable futures are exposed during rollout.

All four subtasks share this closed-loop architecture, differing in observation inputs and evaluation criteria:

| Subtask | World Model Conditioning | Closed-Loop Execution & Criterion | Official Episodes |
|---|---|---|---|
| Active Recognition (AR) | Current view + candidate observation action | Habitat / MP3D (SAM 2.1 tracks target bounding box) | 551 |
| Active Embodied QA (A-EQA) | Current view + candidate action + question | Habitat / HM3D (OpenEQA judge compares against reference answer) | 184 |
| Image-Goal Navigation (IGNav) | Current view + candidate action + goal image | Habitat / HM3D (distance threshold checks goal arrival) | 144 |
| Robotic Manipulation (Manipulation) | Current view + candidate end-effector action | RLBench / CoppeliaSim (RLBench task success predicate) | 200 |

All four tasks permit multiple world-model calls within a single episode, tracked in `world_model_calls` (`core.json` and `calls.jsonl`). This page covers data, environments, services, and configs. See [Generative Models](../generation.md#generative-models) for target model integration.

## Entry Points

| Field | Value |
|---|---|
| Benchmark ID | `world-in-world-ar`, `world-in-world-aeqa`, `world-in-world-ignav`, `world-in-world-manipulation` (historical bridge entry points use `cosmos-` / `wan-` / `matrix-` prefixes) |
| Protocol | `generation.image_text_to_video` (Matrix entry points use `generation.camera_to_video` with 85-frame camera conditioning) |
| Default Planner / Answerer | `Qwen/Qwen2.5-VL-72B-Instruct-AWQ`, single-GPU vLLM service (`--tensor-parallel-size 1`) |
| Default Judge | AR native evaluator, A-EQA OpenEQA judge (defaults to `openai` / `gpt-4o`, switchable to local vLLM), IGNav native distance criterion, and Manipulation RLBench success criterion |
| Pinned Source | `ningxinhu52-maker/world-in-world@9d01cb70`, prepared and patched by `suite setup` |

Entry points and primary native metrics for the four subtasks:

| Subtask | Benchmark ID | Data & Simulator | Primary Metrics |
|---|---|---|---|
| [Active Recognition](#ar) (AR) | `world-in-world-ar` | MP3D / Habitat | Recognition accuracy, trajectory length |
| [Active Embodied QA](#a-eqa) (A-EQA) | `world-in-world-aeqa` | HM3D / Habitat | QA score, exploration efficiency |
| [Image-Goal Navigation](#ignav) (ImageNav upstream, IGNav in framework) | `world-in-world-ignav` | HM3D / Habitat | SR, SPL |
| [Robotic Manipulation](#manipulation) (Manipulation) | `world-in-world-manipulation` | RLBench / CoppeliaSim | Task success rate |

Generic entry points use `generation.image_text_to_video`. Entry points prefixed with `wan-`, `cosmos-`, and `matrix-` preserve historical bridge protocols, with Matrix using camera conditioning. The historical Manipulation prompt proxy conveys candidate operations via text descriptions. See the [examples directory](../../../examples/world-in-world/README.md) for full protocol configs.

## Data Acquisition

On your first run, pick a preparation path based on your target tasks. The authors publish **episode manifests and navigation goal images** on Hugging Face. For example, the AR manifest specifies each episode's starting pose and target object while referencing `2azQ1b91cZZ/2azQ1b91cZZ.glb`, a 3D scene rendered by Habitat that is distributed separately by Matterport. [Hugging Face file list](https://huggingface.co/datasets/zonszer/WIW_datasets/tree/e5212bc86004a2a97e71a3c96afcb82c6a906ff9/eval_datasets)

| Target Task(s) | Access Required | Steps on This Page |
|---|---|---|
| AR (Active Recognition) | First-time MP3D download requires requesting access from the MP3D maintainers | 1 → 2 (HF) → 3A (MP3D) → 4 |
| A-EQA & IGNav | First-time HM3D download requires Matterport access approval and an API token (shared by both tasks) | 1 → 2 (HF) → 3B (HM3D) → 4 |
| Manipulation | Demos are public inside the pinned repo and can be extracted directly | 1 → 3C (RLBench) → 4 |
| All four tasks | Both MP3D and HM3D access | Run all steps |

If your team already has authorized copies covering the required scenes, place them in the layout below and skip the corresponding download steps.

### 1. Directories and Tools

The commands below target Linux / Bash, run from `WorldAAKit/`, and keep exported variables in the same shell. Required tools: Python 3, Git, `curl`, `tar`, `unzip`, and `rsync`. On first use of the Hugging Face CLI, install it with `python -m pip install -U huggingface_hub` and verify with `hf --help` (not needed if running Manipulation only).

```bash
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WIW_DATA_ROOT="$WORLDAAKIT_DATA/world-in-world"
export WIW_MANIP_DATA_ROOT="$WIW_DATA_ROOT/manipulation"
export WIW_DOWNLOADS="${WIW_DOWNLOADS:-$HOME/.cache/world-in-world-downloads}"
mkdir -p "$WIW_DATA_ROOT" "$WIW_DOWNLOADS"
```

<a id="wiw-data-layout"></a>

Expected default directory layout (episode files reference scene paths directly, so preserve every scene's original directory name when extracting):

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

### 2. Download Public Episode Manifests and Goal Images

Download the four public files below directly for AR, A-EQA, and IGNav (no gated HF access needed). Keep the `.gz` and `.zip` archives intact, as IGNav unpacks goal images inside its run directory. [WIW_datasets](https://huggingface.co/datasets/zonszer/WIW_datasets/tree/e5212bc86004a2a97e71a3c96afcb82c6a906ff9)

```bash
hf download zonszer/WIW_datasets \
  eval_datasets/AR/episodes_AR.json.gz \
  eval_datasets/AEQA/episodes_AEQA.json.gz \
  eval_datasets/IGNav/episodes_IGNav.json.gz \
  eval_datasets/IGNav/igdataset_goal_imgs.zip \
  --repo-type dataset --revision e5212bc86004a2a97e71a3c96afcb82c6a906ff9 \
  --local-dir "$WIW_DATA_ROOT/WIW_datasets"

# Verify gzip integrity of all three episode manifests and CRC of the IGNav goal-image archive.
gzip -t "$WIW_DATA_ROOT"/WIW_datasets/eval_datasets/{AR/episodes_AR,AEQA/episodes_AEQA,IGNav/episodes_IGNav}.json.gz
unzip -tq "$WIW_DATA_ROOT/WIW_datasets/eval_datasets/IGNav/igdataset_goal_imgs.zip"
```

### 3A. Request and Download MP3D (AR)

1. Download and sign the **Terms of Use** form from the **Data** section of the Matterport3D project page and email the signed copy from an institutional address to `matterport3d@googlegroups.com`. [Official MP3D instructions](https://github.com/niessner/Matterport#data)
2. Once approved, follow the email instructions to obtain `download_mp.py` and save it as `$WIW_DOWNLOADS/download_mp.py`. You can complete Step 2 while awaiting approval.
3. Run the commands below (`--task habitat` selects Habitat-format scene archives). The downloader runs in a separate Python 2.7 environment, while subsequent validation uses Python 3. [Official Habitat dataset guide](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset)

```bash
conda create -y -n mp3d-download python=2.7
conda run --no-capture-output -n mp3d-download python "$WIW_DOWNLOADS/download_mp.py" \
  --task habitat -o "$WIW_DOWNLOADS/mp3d-release"
MP3D_ZIP=$(find "$WIW_DOWNLOADS/mp3d-release" -type f -iname '*.zip' -print -quit)
```

If you already have an authorized Habitat archive, set `MP3D_ZIP=/absolute/path/to/habitat.zip` and continue below. After extraction, each scene directory should contain matching `.glb`, `.navmesh`, `.house`, and `_semantic.ply` files.

```bash
(
  set -eu
  mkdir -p "$WIW_DOWNLOADS/mp3d-unpacked" "$WIW_DATA_ROOT/scene_datasets/mp3d"
  unzip -n "${MP3D_ZIP:?Please set MP3D_ZIP to the Habitat scene archive}" -d "$WIW_DOWNLOADS/mp3d-unpacked"
  # Locate the unpacked root via a known AR scene, handling archives with extra wrapper folders.
  glb=$(find "$WIW_DOWNLOADS/mp3d-unpacked" -path '*/2azQ1b91cZZ/2azQ1b91cZZ.glb' -print -quit)
  test -n "$glb"
  rsync -a "$(dirname "$(dirname "$glb")")/" "$WIW_DATA_ROOT/scene_datasets/mp3d/"
  curl -fL --retry 3 https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json \
    -o "$WIW_DATA_ROOT/scene_datasets/mp3d/mp3d.scene_dataset_config.json"
)
```

### 3B. Request and Download HM3D val (A-EQA, IGNav)

1. Sign in to Matterport, open **Settings → Developer Tools**, choose **Request Access** under **Habitat - Matterport 3D Research Dataset**, describe your research use, and accept the terms. [HM3D access portal](https://matterport.com/partners/meta)
2. Once approved, generate an API token in **Developer Tools** and record the **token ID** and **token secret**. Enter the token ID when prompted below and the token secret when `curl` asks for a password. [Developer Tools](https://my.matterport.com/settings/account/devtools) · [Habitat authentication notes](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#downloading-hm3d-with-the-download-utility)
3. Download and extract the three v0.2 validation tarballs: `habitat` (render & navigation meshes), `semantic-annots` (semantic annotations), and `semantic-configs` (scene configs). Total download is ~5.3 GB plus extraction space, shared by both tasks. [HM3D release manifest](https://github.com/matterport/habitat-matterport-3dresearch)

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

If downloads fail with HTTP 401/403 or `tar` reports an invalid archive, verify your account's HM3D access and token. If a cached file contains an HTML login page, remove it and re-download. When complete, `scene_datasets/hm3d/` should contain `val/` and `hm3d_annotated_basis.scene_dataset_config.json`.

### 3C. Extract Public RLBench Demos (Manipulation)

The pinned repository includes 50 demo episodes for each of 4 tasks. The script below extracts the saved observations, variation descriptions, and variation numbers for both the 4-episode example and the full 200-episode evaluation. If `WIW_SRC` is already checked out per the environment section, its Git objects are reused directly. [Pinned demo directory](https://github.com/ningxinhu52-maker/world-in-world/tree/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/world-in-world-manip/data)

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

<a id="data-validation"></a>

### 4. Validate Selected Tasks

All four tasks are validated by default. If you prepared only a subset, set e.g. `export WIW_TASKS=AR` or `export WIW_TASKS=AEQA,IGNav`, and run `unset WIW_TASKS` before a full check.

```bash
python - <<'PYTHON'
import gzip, json, os, zipfile
from pathlib import Path

root = Path(os.environ["WIW_DATA_ROOT"])
episodes = root / "WIW_datasets/eval_datasets"
counts = {"AR": 551, "AEQA": 184, "IGNav": 144, "Manipulation": 200}
tasks = [t.strip() for t in os.environ.get("WIW_TASKS", ",".join(counts)).split(",")]
if not set(tasks) <= counts.keys():
    raise ValueError(f"WIW_TASKS must be chosen from {', '.join(counts)}")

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
            assert goals.testzip() is None, "Goal image zip integrity check failed"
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

A full check prints `AR 551`, `AEQA 184`, `IGNav 144`, `Manipulation 200` (or only the selected task lines). Next, follow [Environment Setup](#environment-setup) to install the task's solver and services, pick the YAML in the corresponding task section, and start evaluation per [Running and Results](#running-and-results).

## Environment Setup

### Main Environment Self-Check

The main environment transfers images and decodes videos returned by the world model using NumPy, Pillow, and OpenCV or PyAV. Verify these dependencies in your existing core environment before setting up task solvers:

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

### Prepare the Pinned Source Checkout

On a Linux x86_64 simulation node, start from the WorldAAKit root directory. AR, A-EQA, and IGNav require only Habitat, while Manipulation requires only RLBench. If you already have the target environment, jump straight to the self-check at the end of that subsection. Keep this source directory intact because editable installs reference it directly.

```bash
export WIW_KIT="$PWD"
export WIW_SRC="${WIW_SRC:-$HOME/world-in-world-native}"
if [ ! -d "$WIW_SRC/.git" ]; then
  git clone https://github.com/ningxinhu52-maker/world-in-world.git "$WIW_SRC"
  git -C "$WIW_SRC" checkout --detach 9d01cb70b519a68e51dde235f269d1e9bda9e671
fi
test "$(git -C "$WIW_SRC" rev-parse HEAD)" = 9d01cb70b519a68e51dde235f269d1e9bda9e671
```

This checkout provides the OpenEQA, AMSolver, and PyRep source trees needed for installation. During evaluation, `worldaakit suite setup` prepares the pinned solver with WorldAAKit patches inside the run directory. [Upstream environment setup](https://github.com/World-In-World/world-in-world/blob/main/docs/01_setup_env.md)

### Habitat (AR, A-EQA, IGNav)

Install headless Habitat-Sim 0.2.5 with Bullet on an EGL-capable NVIDIA node. The commands below install Python 3.9, CUDA 12.1 PyTorch, and the pinned Habitat-Lab / Habitat-Baselines revision. NumPy 1.26.4 is required by that Habitat-Lab revision. [Habitat-Lab requirements](https://github.com/facebookresearch/habitat-lab/blob/094d6be2f9d057e4781a68ae792132895fd4d3d0/habitat-lab/requirements.txt)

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

Select this environment via `benchmark.options.environment` in YAML. If using a separate Habitat-Lab checkout, set `habitat_source_root` to the parent directory containing `habitat-lab/` and `habitat-baselines/`. WorldAAKit's patch aligns A-EQA cubemap face size to 256 px while leaving the Habitat-Baselines defaults above untouched.

### RLBench (Manipulation)

This section sets up the `vlm-igenex` route used by the examples, loading AMSolver tasks and pinned PyRep from the WiW repository with CoppeliaSim 4.1.0. Choose a Linux build compatible with your host (the archive below is the Ubuntu 20.04 build used upstream). The node requires a C/C++ compiler toolchain, OpenGL, and an active X display.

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
# Ultralytics depends on opencv-python; install only opencv-python to avoid duplicate cv2 wheels.
sed '/^opencv-python-headless/d' "$NATIVE_ENVS/requirements.txt" > "$CONDA_PREFIX/wiw-amsolver-requirements.txt"
python -m pip install 'opencv-python==4.11.0.86' \
  -r "$CONDA_PREFIX/wiw-amsolver-requirements.txt" -r "$WIW_MANIP_SRC/requirements.txt"
python -m pip install --no-build-isolation -e "$NATIVE_ENVS"
python -c 'from pyrep import PyRep; import amsolver, hydra, gymnasium, torch, cv2, openai'
```

Point `WIW_MANIP_DATA_ROOT` to the directory containing `push_buttons/` and the other task folders. The examples pass `WIW_COPPELIASIM_ROOT` to child processes via `simulator_root`. The Cosmos manipulation example uses X display `:99`. Run the verification below on the simulation node. On headless nodes supporting virtual displays, start `Xvfb :99 -screen 0 1280x1024x24 +extension GLX` in a separate terminal first. The display must also expose a working OpenGL context for rendering.

```bash
export WIW_MANIP_DATA_ROOT="$WORLDAAKIT_DATA/world-in-world/manipulation"
test -s "$WIW_MANIP_DATA_ROOT/push_buttons/variation0/episodes/episode0/low_dim_obs.pkl"
DISPLAY=:99 glxinfo -B
```

Once the environment self-check succeeds, switch back to the control environment in the same terminal and pick a task config below. All `worldaakit suite` commands run from the WorldAAKit root directory.

```bash
conda activate worldaakit-core
cd "$WIW_KIT"
```

## Models and Services

### Target World Model

The single-episode Edge examples for AR and A-EQA evaluate `cosmos3-edge` (`i2v` endpoint). Download `nvidia/Cosmos3-Edge` per [Edge Base Weights](README.md#edge-base-weights) and create `worldaakit-cosmos3` per [Edge Generation Environment](README.md#edge-generation-environment). Example YAMLs default to that environment (overridable via `COSMOS_ENV`) and set `models[].options.gpus` to `[0]`.

### Planner and Answerer

vLLM runs in a dedicated serving environment. See [Edge Chat Service Environment](README.md#edge-chat-service-environment) for setup. The pinned upstream script `downstream/scripts/vllm_dsai.sh` configures a 16,384 context length and up to 48 images per request.

The default planner and answerer is `Qwen2.5-VL-72B-Instruct-AWQ`. Quantized weights occupy ~40 GB and fit on a single GPU, so pin `--tensor-parallel-size 1` rather than the legacy practice of assigning GPUs 0–3 with TP=4.

Partition node GPUs into three non-overlapping pools: **1 GPU for the benchmark (Habitat simulator + SAM 2 detection co-located), 1 GPU for the VLM service, and all remaining GPUs for the generative world model.**

| Job GPUs | World Model (`WIW_MODEL_GPUS`) | Benchmark (`WIW_SIM_GPU`) | VLM Service (`CUDA_VISIBLE_DEVICES`) |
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

Split the VLM across 2 GPUs only if VRAM is insufficient, reducing the world-model GPU count accordingly. Keep the benchmark GPU dedicated.

### Detection Services

The solver connects over TCP to the World-in-World worker manager. Start the service required by your task. Both services can share one copy of the SAM 2.1 weights. [Pinned worker config](https://github.com/ningxinhu52-maker/world-in-world/blob/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/utils/workers_cfg.py)

| Task | `--worker_type` | Detection Model | Solver Address Variable | Example Port |
|---|---|---|---|---|
| AR | `sam2` | SAM 2.1 Hiera Base+: tracks target from initial bounding box | `WIW_SAM2_HOST` | 6001 |
| A-EQA | `gd_sam2` | YOLO-World X detects object classes, followed by SAM 2.1 segmentation & tracking | `WIW_GROUNDING_SAM2_HOST` | 6002 |

**Prepare the detection environment.** Run once on a Linux node with an NVIDIA GPU after completing "Prepare the Pinned Source Checkout" above. Install a separate Python 3.10 environment with CUDA 12.4 PyTorch. [Upstream SAM 2 setup](https://github.com/World-In-World/world-in-world/blob/main/docs/01_setup_env.md#environment-for-sam2--grounding-sam2-deployment) · [Pinned requirements](https://github.com/ningxinhu52-maker/world-in-world/blob/9d01cb70b519a68e51dde235f269d1e9bda9e671/downstream/api_models/env_config/sam2.txt)

```bash
export WIW_SRC="${WIW_SRC:-$HOME/world-in-world-native}"
conda create -y -n wiw-repro-sam2 python=3.10 pip
conda activate wiw-repro-sam2
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install wheel packaging
cd "$WIW_SRC"
python -m pip install --no-build-isolation -r downstream/api_models/env_config/sam2.txt
```

**Download checkpoints.** Ensure `WORLDAAKIT_MODELS` is set to the absolute models directory. Both tasks need the first checkpoint. Skip the second block if running AR only. [Official SAM 2.1 weights](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh) · [Ultralytics release](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

```bash
export WIW_SAM2_ROOT="${WORLDAAKIT_MODELS:?Please set WORLDAAKIT_MODELS}/world-in-world"
mkdir -p "$WIW_SAM2_ROOT/checkpoints"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o "$WIW_SAM2_ROOT/checkpoints/sam2.1_hiera_base_plus.pt"
```

```bash
# A-EQA additionally requires YOLO-World and CLIP ViT-B/32 for encoding class names
export WIW_YOLO_WORLD_PATH="$WIW_SAM2_ROOT/yolov8x-world.pt"
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-world.pt \
  -o "$WIW_YOLO_WORLD_PATH"
python -c 'import clip; clip.load("ViT-B/32", device="cpu")'
```

**Start the service.** Run the following in a dedicated terminal for each task and keep it running. Set `TASK=ar` or `TASK=aeqa` and adjust the GPU index for your host. Launch from the pinned source root so A-EQA can locate the repository's ScanNet200 class list.

```bash
conda activate wiw-repro-sam2
cd "${WIW_SRC:-$HOME/world-in-world-native}"
export WIW_PLATFORM=Repro WIW_SAM2_PYTHON="$CONDA_PREFIX/bin/python"
export WIW_SAM2_ROOT="${WORLDAAKIT_MODELS:?Please set WORLDAAKIT_MODELS}/world-in-world"
export WIW_YOLO_WORLD_PATH="$WIW_SAM2_ROOT/yolov8x-world.pt"
export CUDA_VISIBLE_DEVICES=6   # Co-located with Habitat sim; use 0 on a dedicated detection node
TASK=ar                        # Change to aeqa for A-EQA
case "$TASK" in
  ar)   worker=sam2;    port=6001 ;;
  aeqa) worker=gd_sam2; port=6002 ;;
esac
PYTHONPATH="$PWD" python -u downstream/utils/worker_manager.py \
  --worker_type "$worker" --num_workers 1 --exp_id "detect-$TASK" \
  --host 127.0.0.1 --port "$port"
```

**Verify readiness.** The AR worker log should print `Initialized SAM2VideoPredictor`, and the A-EQA worker log should print `Initialized GroundingSAM2`. If the manager is listening but model initialization failed, inspect worker logs under `$WIW_SRC/downstream/logs/detect-ar/sam2_worker/` or `detect-aeqa/grounding_sam2_worker/` on the service node.

On the **solver node**, export the address variables per the task sections below and verify connectivity. Across separate nodes, bind the manager's `--host` to a reachable cluster IP, set the same `host:port` on the solver side, and ensure both nodes can read and write episode artifacts at identical paths. Once the port responds, run a `limit: 1` example to confirm an end-to-end detection call.

```bash
# AR
nc -vz "${WIW_SAM2_HOST%:*}" "${WIW_SAM2_HOST##*:}"
# A-EQA
nc -vz "${WIW_GROUNDING_SAM2_HOST%:*}" "${WIW_GROUNDING_SAM2_HOST##*:}"
```

## Scoring Weights

Evaluation simultaneously uses planner, world-model, and detection weights at the locations below.

| Asset | Role | Config Variable | Example Location (under `$WORLDAAKIT_MODELS/`) |
|---|---|---|---|
| Qwen2.5-VL-72B-Instruct-AWQ | Planner & answerer | `vllm_hosts` / `WIW_VLLM_HOST` | `Qwen/Qwen2.5-VL-72B-Instruct-AWQ` |
| Cosmos3-Super I2V | Target world model for the 4 main examples | `WIW_COSMOS_CHECKPOINT`, `WIW_COSMOS_ENV`, `WIW_MODEL_GPUS` | User-supplied |
| Cosmos3-Edge | Target world model for `*-cosmos3-edge.yaml` | `models[].options.checkpoint`, `models[].options.gpus` | `nvidia/Cosmos3-Edge` |
| SAM 2.1 Hiera Base+ | AR object tracking, A-EQA segmentation | `WIW_SAM2_ROOT` (passed via worker `--ckpt_path`) | `world-in-world/checkpoints/sam2.1_hiera_base_plus.pt` |
| YOLO-World X | A-EQA category detection | `WIW_YOLO_WORLD_PATH` | `world-in-world/yolov8x-world.pt` |
| CLIP ViT-B/32 | A-EQA class-name encoding | Runtime cache | Downloaded on first `clip.load` |

Cosmos3-Edge comes from the public Hugging Face snapshot, identical to [Edge Base Weights](README.md#edge-base-weights):

```bash
hf download nvidia/Cosmos3-Edge --local-dir "$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge"
```

Cosmos3-Super I2V weights must be provided by the user and are not downloaded by the examples. See [Detection Services](#detection-services) above for SAM 2.1 and YOLO-World downloads.

## Examples

Example configs live in [`examples/world-in-world/`](../../../examples/world-in-world/). Relative paths inside YAML files resolve relative to the YAML file's directory, while GPUs and ports are injected via `${WIW_*}` environment placeholders with no hardcoded GPU IDs.

### Single Model Across All Four Tasks

`ar.yaml`, `aeqa.yaml`, `ignav.yaml`, and `manipulation.yaml` all bind `cosmos3-super-image2video` with identical inference parameters (81 frames, 832×480, 10 steps, guidance 6.0, shift 5.0, seed 42), differing only in benchmark options.

| Config | Task | Scale | Additional Required Variables |
|---|---|---|---|
| [ar.yaml](../../../examples/world-in-world/ar.yaml) | AR | 4 episodes (`limit: 4`) | `WIW_SAM2_HOST` |
| [aeqa.yaml](../../../examples/world-in-world/aeqa.yaml) | A-EQA | 4 episodes (`limit: 4`) | `WIW_GROUNDING_SAM2_HOST`, `WIW_JUDGE_HOST` |
| [ignav.yaml](../../../examples/world-in-world/ignav.yaml) | IGNav | 4 episodes (`limit: 4`) | — |
| [manipulation.yaml](../../../examples/world-in-world/manipulation.yaml) | Manipulation | 4 variation/episode pairs | `WIW_MANIP_*`, `WIW_COPPELIASIM_ROOT` |

All four require `WIW_OUTPUT_ROOT`, `WIW_DATA_ROOT`, `WIW_COSMOS_CHECKPOINT`, `WIW_COSMOS_ENV`, `WIW_MODEL_GPUS`, and `WIW_VLLM_HOST`. AR, A-EQA, and IGNav additionally require `WIW_HABITAT_ENV`, `WIW_HABITAT_SOURCE_ROOT`, and `WIW_SIM_GPU`.

### Other Model Bindings

| Model | Config | Tasks Covered | Scale & Purpose |
|---|---|---|---|
| Cosmos3-Edge (`cosmos3-edge`) | `ar-cosmos3-edge.yaml`, `aeqa-cosmos3-edge.yaml` | AR, A-EQA | 1 episode (fast smoke test with a small model) |
| Matrix-Game 3.5 (`matrix-game-3.5-base`) | `matrix-{ar,aeqa,ignav,manipulation}.yaml` | All 4 | 4 episodes, 85-frame camera conditioning |
| Wan2.2 TI2V-5B official (`wan2.2-ti2v-5b-official/i2v`) | `wan-{ar,aeqa,ignav}.yaml` | AR, A-EQA, IGNav | 4-episode subset |
| Wan2.2-I2V-A14B (`wan2.2-i2v-a14b-official`) | `wan-a14b-{ar,aeqa,ignav}.yaml` | AR, A-EQA, IGNav | 4-episode subset |
| Wan2.2-I2V-A14B single-episode | `wan-a14b-{ar,aeqa,ignav}-smoke.yaml`, `wan-a14b-manipulation.yaml` | All 4 | 1 episode (verifies adapter → bridge → solver → evaluator) |
| MiniMax-H3 (`minimax-h3`) | `minimax-h3-{ar,aeqa,ignav}.yaml` | AR, A-EQA, IGNav | 2 episodes (`limit: 2`) |

These configs bind historical bridge protocols with distinct environment variables: Matrix uses `WIW_MATRIX_*`, Wan TI2V uses `WIW_WAN_*`, and A14B uses `WIW_WAN_A14B_*` (with one exception: `wan-a14b-ar-smoke.yaml` uses `WIW_WAN22_*`—take care when copying env blocks). See the [examples directory](../../../examples/world-in-world/README.md) for complete documentation of every config.

### Batch Scripts

| Script | Coverage | Notes |
|---|---|---|
| `run.sh` | Four Cosmos3-Super configs | Defaults to `plan` only (no model load, no GPU allocation) |
| `matrix-run.sh` | Three Matrix configs | Same as above |
| `wan-run.sh` | Three Wan TI2V configs | Same as above |
| `smoke-run.sh` | Four Wan A14B single-episode configs | Same as above |

Each script progresses through `plan` → `setup` → `doctor` → `run`, e.g., `bash examples/world-in-world/run.sh ar plan`.

## AR

Active Recognition consists of 551 MP3D episodes. The planner selects observation actions to gather subsequent views and identify the target object. Required data: `eval_datasets/AR/episodes_AR.json.gz` and `scene_datasets/mp3d/`.

Configure the SAM2 service via `sam2_host`, simulation GPU via `WIW_HABITAT_GPU`, and world-model GPU via `models[].options.gpus`. The snippet below runs the single-episode Cosmos3-Edge smoke test. To run the 4-episode Cosmos3-Super config, switch `CONFIG` to [`ar.yaml`](../../../examples/world-in-world/ar.yaml) and add `WIW_COSMOS_*` and `WIW_OUTPUT_ROOT` per [Examples](#examples). [Example YAML](../../../examples/world-in-world/ar-cosmos3-edge.yaml)

```bash
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_VLLM_HOST=127.0.0.1:8000 WIW_SAM2_HOST=127.0.0.1:6001
export WIW_HABITAT_GPU=6   # Use 2 on a 4-GPU node. The model uses GPU 0.
CONFIG=examples/world-in-world/ar-cosmos3-edge.yaml
```

`total_size` is the number of completed episodes and `correct` is the number correctly recognized. `accuracy` and `mean_traj_len` come from the native evaluator, and `coverage` is completed episodes divided by 551.

## A-EQA

Active Embodied QA consists of 184 HM3D episodes. The planner explores the scene to answer a question, the answerer produces free-form text, and the OpenEQA judge compares it against the reference answer. Required data: `eval_datasets/AEQA/episodes_AEQA.json.gz` and `scene_datasets/hm3d/`.

Configure Grounding-SAM2 via `grounding_sam2_host`. By default, `evaluator_service` is `openai` and `evaluator_model` is `gpt-4o`, reading credentials from `OPENAI_API_KEY`. Override the credential variable with `evaluator_api_key_env`, or switch judge backends via `evaluator_service`, `evaluator_host`, and `evaluator_model`. The snippet below runs the single-episode Cosmos3-Edge smoke test. To run the 4-episode Cosmos3-Super config, use [`aeqa.yaml`](../../../examples/world-in-world/aeqa.yaml), which also requires `WIW_JUDGE_HOST`. [Example YAML](../../../examples/world-in-world/aeqa-cosmos3-edge.yaml)

```bash
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_VLLM_HOST=127.0.0.1:8000 WIW_GROUNDING_SAM2_HOST=127.0.0.1:6002
export WIW_HABITAT_GPU=6   # Use 2 on a 4-GPU node. The model uses GPU 0.
: "${OPENAI_API_KEY:?Please set OPENAI_API_KEY for the A-EQA judge}"
CONFIG=examples/world-in-world/aeqa-cosmos3-edge.yaml
```

`total_size` and `valid_size` record completed episodes and validly judged episodes respectively. `valid_score` and `mean_score` come from the native evaluator, while `mean_traj_len` and `mean_efficiency` capture exploration cost. `coverage` is completed episodes divided by 184. Always verify the judge service and model when comparing runs.

## IGNav

Image-Goal Navigation tasks the agent with reaching the location depicted in a goal image. Required data: `eval_datasets/IGNav/episodes_IGNav.json.gz`, `eval_datasets/IGNav/igdataset_goal_imgs.zip`, and HM3D validation scenes. Results report success rate (`sr`), success weighted by path length (`spl`), and mean trajectory length (`mean_traj_len`). [Navigation config](../../../examples/world-in-world/ignav.yaml)

The IGNav config defines no defaults—omitting any variable below causes `suite plan` to fail. IGNav does not call a detection service (`WIW_SAM2_HOST` is not needed). Keep `WIW_SIM_GPU` separate from the world model and VLM GPUs.

```bash
export WIW_OUTPUT_ROOT=/absolute/path/to/worldaakit-results
export WIW_DATA_ROOT=/absolute/path/to/world-in-world/data
export WIW_COSMOS_CHECKPOINT=/absolute/path/to/Cosmos3-Super-Image2Video
export WIW_COSMOS_ENV=worldaakit-cosmos3
export WIW_MODEL_GPUS=0
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_HABITAT_SOURCE_ROOT=/absolute/path/to/world-in-world-native/src/habitat-lab
export WIW_SIM_GPU=6
export WIW_VLLM_HOST=127.0.0.1:8000
CONFIG=examples/world-in-world/ignav.yaml
```

## Manipulation

Robotic Manipulation executes in RLBench and checks task success directly in simulation. Specify the demo root via `manip_data`, simulator directory via `simulator_root`, and tasks via `eval_sets`. The first push-buttons demo requires `low_dim_obs.pkl` and companion files under `push_buttons/variation0/episodes/episode0/`. Results report `success_rate` and `avg_planner_steps`. [Manipulation config](../../../examples/world-in-world/manipulation.yaml)

The example fixes `solver_env: vlm-igenex` and `wm_condition_mode: zero_shot_text`, supporting text-conditioned prompt-proxy rollouts only (not action-conditioned prediction). Rendering requires an active X display—the Cosmos example pins `:99`. On headless nodes, launch `Xvfb :99 -screen 0 1280x1024x24 +extension GLX` first.

```bash
export WIW_OUTPUT_ROOT=/absolute/path/to/worldaakit-results
export WIW_DATA_ROOT=/absolute/path/to/world-in-world/data
export WIW_MANIP_DATA_ROOT="$WIW_DATA_ROOT/manipulation"
export WIW_COSMOS_CHECKPOINT=/absolute/path/to/Cosmos3-Super-Image2Video
export WIW_COSMOS_ENV=worldaakit-cosmos3
export WIW_MODEL_GPUS=0
export WIW_MANIP_ENV=worldaakit-world-in-world-manip
export WIW_COPPELIASIM_ROOT=/absolute/path/to/CoppeliaSim_Pro_V4_1_0_Ubuntu20_04
export WIW_VLLM_HOST=127.0.0.1:8000
export DISPLAY=:99
CONFIG=examples/world-in-world/manipulation.yaml
```

## Running and Results

Select your task YAML and assign its path to `CONFIG`. Replace example addresses with actual `host:port` endpoints when using remote services. Run the following in the WorldAAKit main environment:

```bash
worldaakit suite plan --config "$CONFIG"
worldaakit suite setup --config "$CONFIG"
worldaakit suite run --config "$CONFIG" --preflight
```

The `limit: 1` setting in the AR and A-EQA examples runs a single episode and marks the output as `diagnostic`. Remove `limit` to evaluate the full official episode set. `result.json` records metrics, episode manifests, evaluator metadata, and world-model call counts.

### Full Task Options

| Option | Applicable Tasks | Description |
|---|---|---|
| `environment`, `gpu`, `workers` | All | Native Python 3.9 interpreter (WorldAAKit need not be installed inside it), simulation GPU, and parallel solver workers |
| `vllm_hosts`, `planner_model` | All | Service endpoints and planner model name |
| `answerer_model` | AR, IGNav, A-EQA | Answerer model name |
| `limit` | AR, IGNav, A-EQA | Run only the first N episodes (`--episode_index_last`), marking the result as `diagnostic` |
| `frame_size`, `solver_args` | All | Frame resolution returned to the solver (default `480×480`), and extra arguments forwarded to the solver |
| `sam2_host` | AR | SAM2 service address |
| `eval_model`, `grounding_sam2_host` | A-EQA | In-episode self-evaluation model and Grounding-SAM2 service address |
| `evaluator_model`, `evaluator_service`, `evaluator_host`, `evaluator_api_key_env` | A-EQA | Official LLM scoring: `openai` (default, credentials from `OPENAI_API_KEY`) or `vllm` / `sglang` |
| `eval_sets`, `selected_episodes` | Manipulation | RLBench tasks and optional episode selection `{task: [[variation, episode], ...]}` |
| `manip_data`, `simulator_root` | Manipulation | Task data root and CoppeliaSim directory |
| `solver_env`, `manip_backend` | Manipulation | `*-igenex` configuration and `rlbench` backend |
| `solver_timeout_seconds`, `evaluator_timeout_seconds` | All | Individual timeouts for the solver and evaluator subprocesses |

### Integration Architecture and Limitations

- **Decoupled architecture**: The WorldAAKit controller, `BenchmarkAdapter`, and world-model bridge (`bridge.py`) run in the main environment (Python ≥3.10), while the official solver, simulator, and evaluator run in an isolated native Python 3.9 environment without installing WorldAAKit. Any world model implementing `generation.image_text_to_video` (or the camera-conditioned protocol) can be bound directly with zero task logic on the model side.
- **Metadata and comparability**: Result metadata captures `world_model` (ID/version/checkpoint), `world_model_calls`, `frame_size`, `generation_parameters`, `instruments`, and evaluator identity. Changing any of these (especially `frame_size` or the A-EQA judge service) defines a distinct evaluation setting.
- **Manipulation scope**: Only text-conditioned `*-igenex` (and the Cosmos3 text proxy `PROMPT_CONDITIONED_PROXY`) is currently supported, while action-conditioned world models (`wm_condition_mode: action`) are not yet integrated.

### Metrics

Each run unit records the following metrics under `metrics` in `scorecard.json` and `result.json`:

| Metric | Task(s) | Range | Calculation |
|---|---|---|---|
| `total_size` | All 4 | 0–official episodes | Number of completed episodes |
| `coverage` | All 4 | 0–1 | `total_size / official_episodes` (denominators: 551 / 184 / 144 / 200) |
| `correct`, `accuracy` | AR | Count, 0–1 | Correctly recognized episode count and fraction from native evaluator |
| `mean_traj_len` | AR, A-EQA, IGNav | ≥0 | Mean executed steps per episode |
| `valid_size` | A-EQA | 0–184 | Number of episodes with valid judge scores |
| `valid_score`, `mean_score` | A-EQA | 0–1 (judge-defined) | Valid-episode score and mean from native evaluator |
| `mean_efficiency` | A-EQA | ≥0 | Mean QA exploration efficiency per episode |
| `sr`, `spl` | IGNav | 0–1 | Success rate and success weighted by path length |
| `total_num_tasks`, `num_success`, `success_rate` | Manipulation | Count, 0–1 | Successful task count and fraction over attempted tasks |
| `avg_planner_steps` | Manipulation | ≥0 | Mean planner steps per task |

`claim_level` in `result.json` distinguishes partial from complete runs: subsets below the official episode count are labeled `diagnostic`, and only runs that remove `limit` and complete all official episodes are labeled `reproduction`. Subset runs are not directly comparable to leaderboard numbers. A-EQA scores depend on the judge service and model—local vLLM scoring is not equivalent to official GPT-4o scoring.
