# T1 World Understanding

Visual understanding and static planning belong to the T1 World Understanding track. These benchmarks send images, videos, and questions to the evaluated model via the unified `chat` protocol and score outputs against reference answers or deterministic rules using the standard `cases → predict → evaluate` pipeline. For interactive world-model exploration tasks, see [World-in-World](benchmarks/world-in-world.md).

## Benchmarks and Default Splits

| Benchmark ID | Default Split | Questions | Notes |
|---|---|---:|---|
| `video-mme-v2` | `test` | 3,200 | Long-video multi-dimensional understanding (800 groups × 4 questions) |
| `physbench` | `full` | 9,978 | Public labeled subset with 24 malformed questions removed |
| `cv-bench` | `test` | 2,638 | 2D/3D vision-centric evaluation |
| `embspatial-bench` | `test` | 3,640 | Embodied spatial reasoning |
| `pio` | `all` (S1/S2) | 500 | S1/S2 visual grounding (excludes S3) |
| `clevrer` | `validation` | 76,368 | Physical causal and counterfactual reasoning (excludes answerless `test`) |
| `mmsi-bench` | `test` | 1,000 | Multi-image spatial reasoning |
| `vsi-bench` | `full` | 5,130 | Video spatial intelligence |
| `vlabench-static` | `vlm_evaluation_v1.0` | 4,500 | Non-interactive skill-sequence planning |

For pinned data sources, directory layouts, and per-benchmark details, see the [Benchmark Guides](benchmarks/README.md).

## Data Preparation

Each T1 benchmark provides its own data preparation command, `python -m worldaakit.benchmarks._backends.<module>.data`.

```bash
export WORLDAAKIT_DATA=/path/to/worldaakit_data
python -m worldaakit.benchmarks._backends.cv_bench.data download
python -m worldaakit.benchmarks._backends.mmsi_bench.data download
python -m worldaakit.benchmarks._backends.mmsi_bench.data prepare
python -m worldaakit.benchmarks._backends.mmsi_bench.data validate
```

- `download`: Fetches pinned official release files (by revision) for each benchmark. `cv-bench` can run directly from the downloaded official Parquet files.
- `prepare`: Unpacks media assets and builds manifests with separated questions and answers.
- `validate`: Verifies sample counts, unique IDs, media integrity, and answer isolation.

Data is never downloaded automatically during `worldaakit run`. Pre-prepared datasets can be pointed to directly via the benchmark's `data` option.

## Using Local VLMs

The nine `examples/<benchmark-id>/cosmos3-edge.yaml` suites run on GPUs 0–7 by default. Each GPU loads one complete model replica in `worldaakit-core` and processes a different subset of samples. Install the [model dependencies](benchmarks/README.md#edge-base-weights) in that environment. Set `models[].options.gpus` to `[0]` for a single GPU or to your allocated GPU IDs for a smaller pool.

```bash
conda activate worldaakit-core
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --test
worldaakit suite run --config examples/cv-bench/cosmos3-edge.yaml --preflight
```

The examples use `WORLDAAKIT_MODELS` and `WORLDAAKIT_DATA`. Override `checkpoint` and `environment` in the model options or `data` in the benchmark options as needed. To resume an older run, keep its `output_dir` and evaluation settings. If you change prompts or weights, choose a new output directory or use `--no-cache`.

For a single GPU and eight questions from the PhysBench validation split, use the single-pair CLI.

```bash
worldaakit run --model cosmos3-edge --benchmark physbench \
  --model-option environment=worldaakit-core --model-option gpus='[0]' \
  --benchmark-option split=val --benchmark-option limit=8 \
  --output-dir outputs/physbench-local
```

Inference defaults to BF16 with no quantization or CPU/disk offload, and input frame counts, resolutions, and generation budgets are not reduced under `--test`. Videos default to 32 uniformly sampled frames including the first and last frames (longest side 768 px, JPEG quality 90), while `vlabench-static` preserves the original paired PNG images (raw and numbered) without resizing or re-encoding.

## Using OpenAI-Compatible APIs

For `openai-chat`, set `base_url` to a native OpenAI-compatible `/v1/chat/completions` endpoint and `model` to the server-side model name. Videos are sampled into frames by the adapter before submission.

Save `my-cv-bench.yaml` in the repository root:

```yaml
name: cv-bench-api
output_dir: ./outputs/cv-bench-api
models:
  - id: openai-chat
    endpoint: default
    options:
      base_url: https://your-provider.example/v1
      model: your-vision-model
      api_key_env: VISION_API_KEY
    parameters:
      temperature: 0
      max_tokens: 512
benchmarks:
  - id: cv-bench
    options:
      prompt_style: benchmark-v2
```

After exporting `VISION_API_KEY`, run:

```bash
worldaakit suite plan --config my-cv-bench.yaml --test
worldaakit suite run --config my-cv-bench.yaml --test
```

Provider-specific extensions can be passed via `extra_body`. To connect to a server exposed by `worldaakit serve`, use the model option `endpoint_url` (see [Remote Model Serving](serving.md)).

## Protocols, Scoring Conventions, and Inference Parameters

- **Unified `chat` protocol**: Text, image, and video references in messages preserve the original question order, while media are transferred as separate artifacts (0-indexed). Both raw model responses and input traces are stored in prediction records.
- **Inference parameters**: `enable_thinking` is a model option, while `max_tokens` belongs in model `parameters` (`512` is recommended for short answers and `1024` for static planning). Unclosed thinking blocks are never treated as final answers, and context overflow or decoding errors are recorded as task failures rather than fabricating pseudo-predictions.
- **Selectable scoring protocol versions** (affects only the `evaluate` stage cache, allowing re-scoring without re-running inference):

| Option | Default | Optional Historical Replay Versions |
|---|---|---|
| `choice_score_protocol` | `explicit_final_choice_v2` | `legacy_upstream_v1` |
| `mmsi_score_protocol` | `author_regex_v2` | `legacy_author_regex_v1`, `nvidia_release_rule_v1` |
| `vsi_score_protocol` | `nvidia_source_10pt_le` | `official_code_11pt_le`, `paper_formula_10pt_lt` |
| `scoring_protocol` (VLABench) | `vlabench-four-metrics-string-entity-ids-v2` | `upstream-v1` |

- All `mmsi-bench` scoring versions listed above are rule-based and do not invoke an LLM judge.
- `pio` defaults `bbox_output_space` to `per_axis_1000`, which the evaluator converts to normalized coordinates according to the declared convention.
- `physbench` reports official-rule accuracy `metrics.official_accuracy` (%) and strict parsed accuracy `metrics.strict_accuracy` (%), along with domain / subtype / ability / mode breakdowns.

## Unified Proportional Subsets

All nine T1 benchmarks support unified proportional sampling and fixed subset options:

```yaml
benchmark:
  id: clevrer
  options:
    data: ${WORLDAAKIT_DATA}/clevrer
    sample_ratio: 0.1
    sample_seed: 2024
    selection: full
```

- `sample_ratio`: Finite number in `(0, 1]`, default `1.0`.
- `sample_seed`: Non-negative integer, default `2024`.
- `selection`: Default `full`. Applied in order: first select `split`, then apply the fixed `selection` subset, and finally sample without replacement according to `sample_ratio`.

### Sampling Units

| Entry Point | Atomic Sampling Unit |
|---|---|
| `video-mme-v2` | Video group (retains all 4 questions per group) |
| `clevrer` | Scene (retains all questions and options for the scene) |
| `vlabench-static` | Complete episode (retains paired images and skill sequence) |
| `physbench`, `cv-bench`, `embspatial-bench`, `pio`, `mmsi-bench`, `vsi-bench` | Single question (retains all media and options for the question) |

Sampling uses an isolated `random.Random(sample_seed)` instance to draw `max(1, floor(num_units × sample_ratio))` units without replacement, then restores source ordering. Sampling never reads ground-truth answers. When categories are missing, standard aggregation rules apply (no fabricated macro-averages over absent dimensions).

### Optional Fixed Subsets (`selection`)

The following presets are designed for fast regression checks and are **not equivalent to the authors' official splits**:

| Entry Point | `selection` | Fixed Candidate Set |
|---|---|---|
| `video-mme-v2` | `canary` | Coverage subset: 16 videos, 64 questions |
| `video-mme-v2` | `pilot` | Fixed hash subset: 80 videos, 320 questions |
| `clevrer` | `canary` | 8 scenes from each of the 4 validation partitions (32 scenes total) |
| All 9 entry points | `full` | All candidate units in the active split |

### CLI and Reproducibility Metadata

Set `sample_ratio` / `sample_seed` / `selection` under `benchmark.options` in your YAML config, or pass them directly through the standard single-pair CLI:

```bash
worldaakit run --model cosmos3-edge --benchmark clevrer \
  --benchmark-option sample_ratio=0.1 --benchmark-option sample_seed=2024
worldaakit run --model cosmos3-edge --benchmark video-mme-v2 \
  --benchmark-option selection=pilot --benchmark-option sample_ratio=0.5 --benchmark-option sample_seed=2024
worldaakit suite plan --config examples/cv-bench/cosmos3-edge.yaml
```

- `sample_ratio`, `sample_seed`, and `selection` are `cases`-scoped options, so changing them updates the cache identity. In the result, `metadata.selection` records the selected and actually scored sample IDs along with their SHA-256 digests, and subset evaluations are marked with `partial_dataset: true`.
