# LingBot-World 2.0

WorldAAKit 内置两个官方 LingBot-World 2.0 适配器：

- `lingbot-world-v2-14b-causal-pretrain` — Causal Pretrain 图生视频（`generation.image_text_to_video`）
- `lingbot-world-v2-causal-fast` — 8 卡 Causal Fast 图生视频与相机控制生成（`generation.image_text_to_video`、`generation.camera_to_video`）

> [!IMPORTANT]
> 上游 `robbyant/lingbot-world-v2` 源码与模型权重受 **CC BY-NC-SA 4.0**（非商业、相同方式共享）许可约束。WorldAAKit **不在主包中内置**其上游代码，请按以下步骤自行拉取并在配置中通过 `options.repo` 指定路径。

## 1. 拉取固定版本上游仓库

```bash
git clone https://github.com/robbyant/lingbot-world-v2.git /path/to/lingbot-world-v2
cd /path/to/lingbot-world-v2
git checkout 1895d300d8ac936401689b26389f51cbd36530eb
```

## 2. 创建隔离运行环境

可使用仓内提供的环境定义（[environment.yaml](../../../src/worldaakit/models/_backends/lingbot_world_v2/environment.yaml)）创建 `worldaakit-lingbot` Conda 环境，或直接用 `options.environment` 指向已有环境：

```bash
conda env create -f src/worldaakit/models/_backends/lingbot_world_v2/environment.yaml
```

并按 [模型与评分环境](../environments.md) 的说明安装与 CUDA 版本匹配的 FlashAttention。

## 3. 准备模型权重

将对应权重下载到模型目录（如 `$WORLDAAKIT_MODELS`）：

- **Causal Pretrain**：`robbyant/lingbot-world-v2-14b-causal-pretrain`。官方 Pretrain 仓库仅包含 DiT 分片，可通过 `assets_dir` 复用包含 `models_t5_umt5-xxl-enc-bf16.pth`、`Wan2.1_VAE.pth` 与 `google/umt5-xxl` 的目录（或将其直接放在 `checkpoint` 目录内）。
- **Causal Fast**：`robbyant/lingbot-world-v2-14b-causal-fast`（固定版本 `5c33dd40b213598c418fd25bff30fdbd23fd38a7`），需 8 张 GPU 与 `ffmpeg`。

## 4. 配置示例

### Causal Pretrain（I2V）

```yaml
runs:
  - model:
      id: lingbot-world-v2-14b-causal-pretrain
      options:
        repo: /path/to/lingbot-world-v2
        checkpoint: $WORLDAAKIT_MODELS/lingbot-world-v2-14b-causal-pretrain
        assets_dir: $WORLDAAKIT_MODELS/lingbot-world-v2-14b-causal-fast
        gpus_per_worker: 4
    benchmark:
      id: phyground
```

### Causal Fast（I2V 与相机控制）

```yaml
runs:
  - model:
      id: lingbot-world-v2-causal-fast
      options:
        repo: /path/to/lingbot-world-v2
        checkpoint: $WORLDAAKIT_MODELS/lingbot-world-v2-14b-causal-fast
        environment: /path/to/lingbot-env
        ffmpeg: /usr/bin/ffmpeg
        gpus: "0,1,2,3,4,5,6,7"
    benchmark:
      id: stevo-camera
```
