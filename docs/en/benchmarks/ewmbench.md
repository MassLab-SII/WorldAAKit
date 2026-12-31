# EWMBench

**T3 Interactive World Response** · `ewmbench` · Generates robotic manipulation videos from a first frame and instruction, evaluating diversity, scene consistency, trajectory consistency, and semantics.

## Data and Environment

Official source: [agibot-world/EWMBench](https://huggingface.co/datasets/agibot-world/EWMBench).

```bash
hf download agibot-world/EWMBench gt_dataset.tar \
  --repo-type dataset --local-dir "$WORLDAAKIT_DATA/ewmbench"
tar -xf "$WORLDAAKIT_DATA/ewmbench/gt_dataset.tar" -C "$WORLDAAKIT_DATA/ewmbench"
```

After extraction, `data` defaults to `$WORLDAAKIT_DATA/ewmbench/gt_dataset/`, preserving `prompt/introduction.txt`, `prompt/init_frame.png`, and `video/` under each `<task>/<episode>/`.
The full dataset has 21 episodes, generating 3 rollouts each by default (63 videos total).

Scoring uses `worldaakit-ewmbench`, with dependencies prepared per the [pinned upstream revision](https://github.com/AgibotTech/EWMBench/tree/3a5531c0e6b6be51431251ed5617b9e48c852098), plus FFmpeg.
Required weights include EWMBench's DINOv2, YOLO-World, CLIP B/32, CLIP B/16, and the Qwen2.5-VL-7B caption judge, all placed under `worldaakit_models/`.

## Running

Run from the repository root. First set the data, model, scoring weight, and environment variables per the [ready-to-use config](../../../examples/ewmbench/wan2.2-5b.yaml):

```bash
worldaakit suite setup --config examples/ewmbench/wan2.2-5b.yaml
worldaakit suite run --config examples/ewmbench/wan2.2-5b.yaml --preflight
```

The example generates with Wan2.2-TI2V-5B and runs scoring and the caption judge in isolated environments. Results report all four metric categories separately.

`semantics.logic_constraints` is the fraction of evaluated trials whose caption judge reports that the logical constraints were satisfied. Each trial needs one `Overall_Constraints` verdict. The scorer accepts booleans, 0 or 1, and their string forms. Missing or unrecognized verdicts stop scoring. Cached runs recompute this metric from the saved raw verdicts without calling the judge again.
