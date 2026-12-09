# LingBot-World 2.0

WorldAAKit integrates two official LingBot-World 2.0 adapters:

- `lingbot-world-v2-14b-causal-pretrain` — Causal Pretrain I2V (`generation.image_text_to_video`)
- `lingbot-world-v2-causal-fast` — 8-GPU Causal Fast I2V & camera-conditioned generation (`generation.image_text_to_video`, `generation.camera_to_video`)

> [!IMPORTANT]
> Upstream `robbyant/lingbot-world-v2` source code and model weights are governed by **CC BY-NC-SA 4.0** (NonCommercial, ShareAlike). WorldAAKit does **not** bundle LingBot-World 2.0 upstream code. Prepare a local checkout yourself and pass its path via `options.repo`.

## 1. Clone the Pinned Upstream Repository

```bash
git clone https://github.com/robbyant/lingbot-world-v2.git /path/to/lingbot-world-v2
cd /path/to/lingbot-world-v2
git checkout 1895d300d8ac936401689b26389f51cbd36530eb
```

## 2. Create the Isolated Environment

Create the `worldaakit-lingbot` Conda environment using the bundled specification ([environment.yaml](../../../src/worldaakit/models/_backends/lingbot_world_v2/environment.yaml)), or point `options.environment` to an existing LingBot environment:

```bash
conda env create -f src/worldaakit/models/_backends/lingbot_world_v2/environment.yaml
```

Install a CUDA-matching FlashAttention wheel inside that environment as described in [Model & Judge Environments](../environments.md).

## 3. Prepare Checkpoints

Download the released weights from Hugging Face under your models directory (for example `$WORLDAAKIT_MODELS`):

- **Causal Pretrain**: `robbyant/lingbot-world-v2-14b-causal-pretrain`. The Pretrain upload ships only the DiT shards, so pass `assets_dir` pointing to a 14B release directory that contains `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.1_VAE.pth`, and `google/umt5-xxl` (or place those files directly inside `checkpoint`).
- **Causal Fast**: `robbyant/lingbot-world-v2-14b-causal-fast` (pinned revision `5c33dd40b213598c418fd25bff30fdbd23fd38a7`). Requires 8 GPUs and `ffmpeg`.

## 4. Example Configuration

### Causal Pretrain (I2V)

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

### Causal Fast (I2V & Camera)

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
