# 模型与评分环境

WorldAAKit 对用户保持一条命令，但不会把互相冲突的依赖塞进一个环境。主环境 `worldaakit-core`
运行框架与标准 Hugging Face 模型，安装见[安装指南](installation.md)。与之冲突的模型、裁判和
评分程序使用独立环境，由框架在隔离的 worker 中调用：

| 环境 | 用途 |
|---|---|
| `worldaakit-core` | 框架与 FFmpeg。`hf` 用于 Wan2.2 Diffusers、MiniMax-H3 和标准 Hugging Face 模型，`vllm` 用于 PhyGround 的 `phyjudge-9b` |
| `worldaakit-worldmodelbench` | 裁判 `vila-ewm-qwen2-1.5b`（WorldModelBench） |
| `worldaakit-wan` | Wan 官方后端 `wan2.2-*-official` |
| `worldaakit-physics-iq` | Physics-IQ 评分 |

机器人、仿真等集成的环境说明见各自[Benchmark 手册](benchmarks/README.md)与[机器人与具身评测](robotics.md)。

## 默认环境与覆盖

继承通用基类（`MediaModel`、`LocalChatModel`、`VllmChat`）的模型默认使用主环境，仅当官方栈存在冲突时，
具体 Adapter 才在 `runtime` 中改写 `environment`。裁判归属各自 Benchmark 后端并声明自己的运行环境。
与框架同在主环境的模型仍在独立 worker 中加载，由框架分配 GPU 与分片。

用户用 `environment` 选项改写任一模型、Benchmark 或裁判的环境，取值可以是 conda 环境名（`habitat025`）、
环境目录（`/envs/habitat025`）或解释器绝对路径（`/envs/habitat025/bin/python`）：

```yaml
models:
  - id: wan2.2-ti2v-5b
    options:
      environment: your-model-env
      gpus: [0]
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options:
          environment: your-judge-env
          gpus: [1]
```

| 执行内容 | 环境要求 |
|---|---|
| WorldAAKit、adapter 或框架 worker | Python ≥3.10，安装本项目 |
| 独立官方程序，如 [World-in-World](benchmarks/world-in-world.md) | 按官方要求准备，可用 Python 3.9，无需安装本项目 |

执行 adapter 的独立环境也要安装本项目：在仓库根目录用该环境的 Python 执行 `python -m pip install -e .`。
这只安装框架的基础依赖，worker 预检查会明确报告缺失的包或 adapter。环境不参与缓存匹配，
换环境不会让已有结果失效。独立官方程序的写法见[接入指南](adding-a-benchmark.md#官方程序使用独立环境)。

自行部署的常驻服务（如 vLLM、SAM2）只在 YAML 中填写地址，内置的 vLLM 裁判由框架在其环境中启动。
已有等价环境无须改名：suite 中设置 `environment`，运行脚本则覆盖对应的 `*_ENV` 变量。
示例脚本中 Hugging Face 模型与裁判的环境默认跟随 `WORLDAAKIT_CORE_ENV`。

## VILA

WorldModelBench 的 VILA-EWM 裁判使用独立环境 `worldaakit-worldmodelbench`，依赖 `torch==2.3.0` 和 `transformers==4.46.0`。从零安装、上游提交选择和 GPU 验证命令见 [WorldModelBench 裁判环境](benchmarks/worldmodelbench.md#环境)。

## PhyGround

评分代码已内置。PhyJudge 默认在主环境用 FFmpeg 预处理视频、用 vLLM 推理，仅当 GPU 软件栈冲突时才另配裁判环境，见 [PhyGround 环境](benchmarks/phyground.md#环境)。

## Wan 官方后端

`wan2.2-ti2v-5b` 默认使用 Diffusers checkpoint，在主环境运行，按 endpoint 显式选择 `WanPipeline` 或
`WanImageToVideoPipeline`，不受官方 `wan` 包的 `transformers<=4.51.3` 限制。需要严格复现官方 `generate.py`、
FSDP 或 Ulysses 时，改用 `wan2.2-ti2v-5b-official` 或 `wan2.2-i2v-a14b-official`。

官方后端已内置 TI2V-5B 和 I2V-A14B 的生成代码，固定在
`Wan-Video/Wan2.2@42bf4cfaa384bc21833865abc2f9e6c0e67233dc`。
无需另行克隆源码或设置 `repo`，只需准备官方格式 checkpoint 与独立环境：

```bash
conda create -n worldaakit-wan python=3.10 -y
conda run -n worldaakit-wan pip install -e '.[wan]'
# 必需：按服务器 CUDA、Torch 和 Python 版本安装兼容的 FlashAttention 2 或 3。
# FlashAttention 2 源码构建示例（需要 CUDA toolkit）：
conda run -n worldaakit-wan pip install flash-attn --no-build-isolation
```

`wan` extra 包含这两个模型的推理依赖，不包含其他 Wan 任务或提示词扩写服务。实际运行官方后端需要 CUDA 与 FlashAttention。

## Physics-IQ

Physics-IQ 的 Verified 和 Original 评分器及两套官方描述 CSV 已内置。
仅将 GT 视频与 switch frames 放到 `$WORLDAAKIT_DATA/physics-iq/`，无需评测器 checkout：

```bash
conda create -n worldaakit-physics-iq -c conda-forge --override-channels \
  python=3.10 opencv ffmpeg 'pandas>=2' 'numpy>=1.23.5' joblib pillow tqdm -y
conda run -n worldaakit-physics-iq pip install -e .
```

`ffmpeg` 和 `ffprobe` 必须在评分环境的 PATH 中，评分不需要 Torch、GPU 或绘图库。
将 benchmark 的 `environment` 设为该环境名或已有环境的绝对路径。

评分器使用 OpenCV 的 `avc1` VideoWriter 保存插帧后的参考视频，因此不仅要能解码，
还必须能编码 H.264。某些 PyPI `opencv-python[-headless]` wheel 不带可用的 H.264 编码器。
上面的环境用同一 conda-forge 栈准备 OpenCV 和 FFmpeg，不再用 pip extra 覆盖 OpenCV。
已有环境可先做实际编码检查：

```bash
conda run -n worldaakit-physics-iq python -c 'import cv2, tempfile; from pathlib import Path; d=tempfile.TemporaryDirectory(); w=cv2.VideoWriter(str(Path(d.name)/"probe.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 16, (32,32)); ok=w.isOpened(); w.release(); d.cleanup(); assert ok, "OpenCV avc1/H.264 encoder unavailable"'
```

在 CPU 配额有限的节点上，可设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` 以避免线程争用，评分并行度另由 benchmark 的 `n_process` 控制。
