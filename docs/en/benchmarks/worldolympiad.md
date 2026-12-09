# WorldOlympiad

**T3 Interactive World Response** · `worldolympiad` · Long-video evaluation driven by chunked prompts across three scoring tracks: physics, interaction, and 3D consistency.

## Data and Environment

Official source: [ziplab/WorldOlympiad](https://huggingface.co/datasets/ziplab/WorldOlympiad).

```bash
hf download ziplab/WorldOlympiad \
  general_data.tar.gz gaming_data.tar.gz embodied_data.tar.gz \
  --repo-type dataset --local-dir "$WORLDAAKIT_DATA/worldolympiad"
```

Extract the three release archives into `general/`, `gaming/`, and `embodied/` under `$WORLDAAKIT_DATA/worldolympiad/extracted/`, preserving the relative layout of `test_caption/` and `test/` inside each archive. `data` defaults to `extracted/`, and the three domains contain 200, 400, and 400 tasks respectively.

Scoring uses `worldaakit-worldolympiad`, with dependencies prepared per the [pinned upstream revision](https://github.com/alibaba-damo-academy/WorldOlympiad/tree/bb2e240918d15d822250a33b3504672be545d10d).
Scoring assets include Qwen3-VL-8B, SAM3, and DA3. The example also enables CLIP interaction, which requires its checkpoint.

## Model and Running

No built-in generative model currently implements `generation.worldolympiad.chunked_rollout`. First add a compatible adapter that accepts ordered `chunks` and returns the long video together with the actual start/end `timestamps` of each segment in the generated video.

Configure the model ID, endpoint, model-private options, data, and scoring services in the [config template](../../../examples/worldolympiad/template.yaml), then run from the repository root:

```bash
worldaakit suite setup --config examples/worldolympiad/template.yaml
worldaakit suite run --config examples/worldolympiad/template.yaml --preflight
```

Reports per-track scores and the actually enabled tracks. `combined_score` is the mean of available normalized track scores.
