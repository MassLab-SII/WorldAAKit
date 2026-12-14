# RBench Examples (`rbench-i2v`)

Use `run_full.py` with any model config below to execute the full RBench pipeline (generation → Qwen VLM scoring → motion scoring → 9-category aggregation). For dataset download, judge environments, and scoring details, see the [RBench Handbook](../../docs/en/benchmarks/rbench.md) ([中文手册](../../docs/zh/benchmarks/rbench.md)).

| Config | Model | Prerequisites |
|---|---|---|
| [cosmos3-super.yaml](cosmos3-super.yaml) | Cosmos 3 Super | Cosmos repo, checkpoint, VAE, audio tokenizer, env |
| [cosmos3-nano.yaml](cosmos3-nano.yaml) | Cosmos 3 Nano | Same as above |
| [cosmos3-edge.yaml](cosmos3-edge.yaml) | Cosmos 3 Edge | Same as above |
| [wan2.2-a14b.yaml](wan2.2-a14b.yaml) | Wan2.2 I2V A14B | Wan checkpoint & env, 4 GPUs |
| [minimax-h3.yaml](minimax-h3.yaml) | MiniMax H3 | Running FL2VA server, checkpoint & env |
| [lingbot-v2.yaml](lingbot-v2.yaml) | LingBot World 2.0 | Official repo, checkpoint, env, `ffmpeg`, 8 GPUs |
| [muse-video.yaml](muse-video.yaml) | Muse Video | Compatible gateway URL and `MUSE_VIDEO_API_KEY`, concurrency 10 |
| [vpp2-stage1.yaml](vpp2-stage1.yaml) | VPP2 Stage-1 49f | Official source, Stage-1 checkpoint, Wan2.1 VAE/encoders, env |
| [seedance2.5.yaml](seedance2.5.yaml) | Seedance 2.5 API | `SEEDANCE_API_KEY` |

## Running

From the repository root, prepare `rbench/imgs`, `rbench/prompts`, and the Qwen/motion judge environments per the handbook:

```bash
export WORLDAAKIT_DATA=/absolute/path/to/worldaakit_data
export RBENCH_DATA="$WORLDAAKIT_DATA/rbench"
export WORLDAAKIT_MODELS=/absolute/path/to/worldaakit_models

# Example: Wan2.2 (switch CONFIG and model env vars for other models)
export WAN22_A14B_CHECKPOINT=/absolute/path/to/Wan2.2-I2V-A14B
export WAN22_ENV=/absolute/path/to/wan-python
CONFIG=examples/rbench/wan2.2-a14b.yaml
python examples/rbench/run_full.py "$CONFIG" --setup --preflight
```

The headline 9-category score is written to `evaluation/rbench-full.json` (`metrics.leaderboard_nine_category_avg`, multiply by 100 for percentage). For decoupled generation and scoring across machines, see [rbench-scoring.yaml](rbench-scoring.yaml) and [rbench-combined.yaml](rbench-combined.yaml).

## Model-specific settings

VPP2's full RBench YAML sets seed 42 to match the historical 650-video experiment. Its 49-frame, 6-FPS configuration uses 30 steps, guidance 4, shift 3 and area limit 99841.

For Muse, request five seconds and prepare returned videos before scoring:

```bash
python examples/rbench/run_full.py examples/rbench/muse-video.yaml --setup --preflight --first-five-seconds
```

Five-second returns are retained; ten-second returns are trimmed to their first five seconds using lossless H.264. Originals and hashes are preserved. `aggregate_available.py` aggregates existing Qwen/motion scores over an explicitly recorded subset, including the historical Seedance 646-video run; see the handbook for inputs and commands.

`rbench-generation.yaml` is a generation-only multi-model suite with the same parameters as the individual YAMLs. Run it with `worldaakit suite run --config examples/rbench/rbench-generation.yaml`. `run_full.py` accepts one model YAML and runs generation and scoring for that model.
