# Seedance 2.5 API

The model ID is `seedance2.5`, pinned upstream to `doubao-seedance-2-5-260628`.
By default it connects directly to the official Volcengine Ark API at `https://ark.cn-beijing.volces.com/api/v3`, submitting jobs via `/contents/generations/tasks`, polling `/contents/generations/tasks/{id}`, and downloading and decoding MP4 outputs before handing them to the benchmark judge. When `base_url` points to a `/v1`-compatible gateway (not ending in `/api/v3`), it automatically switches to the `/video/generations` protocol.

Both `generation.text_to_video` and `generation.image_text_to_video` protocols are supported. Local first-frame images are validated and encoded as image data URLs. Images below the minimum dimensions are proportionally upscaled only in the submitted copy, leaving source files and prompts untouched.

## Environment and Credentials

Install the core package in the primary environment from the repository root (PyAV and Pillow are included in base dependencies, so no extra is required):

```bash
python -m pip install -e .
# If .env does not exist yet, copy the template and fill in your API key:
cp -n .env.example .env
```

Example `.env`:

```dotenv
SEEDANCE_API_KEY=your-api-key
SEEDANCE_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
```

- `.env` is gitignored. `worldaakit` automatically loads `.env` from the current working directory at startup (or pass `--env-file PATH`), with existing shell environment variables taking precedence.
- When invoking `EvaluationRunner` directly from Python, call `worldaakit.cli.load_env()` first or export the variables yourself.
- Endpoint URL precedence: model option `base_url` > `SEEDANCE_BASE_URL` > official default URL. The credential variable name can be changed via `api_key_env`. **Never put API tokens in YAML files, model `options`, or `parameters`.**
- The task cache key includes the endpoint URL, so switching service endpoints submits new tasks and incurs new charges.

## Input First-Frame Dimensions

[Official image requirements](https://docs.volcengine.com/docs/ark/video-generation-tutorial?lang=zh&redirect=1) mandate width and height within 300–6000 px and aspect ratio within 0.4–2.5. When a local file or Base64 first frame falls below the minimum size (e.g., WorldModelBench's 320×180 first frames), the adapter upscales it by an integer factor using LANCZOS until both sides are ≥300 px (e.g., 320×180 → 640×360) and submits it as PNG without cropping or modifying the source file. Compliant images are transmitted verbatim. HTTPS image URLs are fetched directly by the server.

Original/submitted dimensions and resampling details are recorded in the task receipt, `video.json`, and the `reference_image` field of prediction provenance. Ordinary dimension parameter errors are never misclassified as content-moderation rejections.

## Default Inference Settings

Upstream API references: [Official Tutorial](https://docs.volcengine.com/docs/ark/seedance-2-5) · [Create Task API](https://docs.volcengine.com/docs/82379/1520757?lang=zh)

| Parameter | Default |
|---|---|
| `resolution` | `720p` |
| `ratio` | `adaptive` (preserves first-frame aspect ratio for I2V) |
| `duration` | `null` (field omitted to use server default duration, and `-1` is rejected) |
| `seed` | `-1` (random, overriding benchmark fixed-seed suggestions) |
| `generate_audio` | `true` |
| `watermark` | `false` |

- The closed parameter schema automatically filters suggestions specific to local diffusion models (steps, CFG, fps, width/height, negative prompt, etc.). Explicitly passing an unsupported parameter raises an error.
- Actual request parameters, server response parameters, and decoded dimensions, frame rate, duration, and audio track info are recorded in `video.json` and prediction provenance. The adapter never crops, pads frames, or changes playback speed to fit a benchmark.

### Per-Benchmark Duration Notes

- **WorldModelBench / PhyGround**: `duration` is omitted by default to use the server's default duration. Note the endpoint, default settings, and actual output duration when reporting scores.
- **Physics-IQ**: Scores only the first 5 seconds and errors on videos shorter than 5 seconds, so [physics-iq-seedance2.5-verified.yaml](../../../examples/physics-iq-verified/physics-iq-seedance2.5-verified.yaml) explicitly sets `model.parameters: {duration: 5, seed: -1}` (leaving randomness to the server).

## Public Configs and CPU/GPU Split Execution

Ready-to-use configs are provided for [WorldModelBench](../../../examples/worldmodelbench/worldmodelbench-seedance.yaml), [PhyGround](../../../examples/phyground/phyground-seedance.yaml), and [VBench 2.0](../../../examples/vbench2/vbench2_seedance2.5.yaml). Generation requires only CPU and an API key, while scoring can run on a separate GPU node (see [Phased Evaluation](../phased-evaluation.md)):

```bash
CONFIG=examples/phyground/phyground-seedance.yaml
# 1. Inspect the plan (submits no API requests)
worldaakit suite plan --config "$CONFIG" --test --skip-score
# 2. Submit generation jobs on a CPU node; re-running resumes without re-submitting accepted jobs
worldaakit suite run --config "$CONFIG" --test --skip-score
# 3. Copy output_dir to a GPU node and run scoring
worldaakit suite doctor --config "$CONFIG" --test --score-from outputs/phyground-seedance
worldaakit suite run --config "$CONFIG" --test --score-from outputs/phyground-seedance
```

Remove `--test` for a full run. Each cell retains `scorecard.json` / `result.json`, and sanitized per-sample errors are saved in `evidence/inference-errors.json`.

### VBench 2.0 Sampling and Budget

The Seedance 2.5 `vbench2` config covers all 18 dimensions (1 video per prompt for the 17 standard dimensions and 20 videos per prompt for Diversity, totaling 1,420 videos in full mode, while `--test` runs 1 prompt per standard dimension plus the first 20-video Diversity group, totaling 37 videos). See the [VBench 2.0 Guide](../benchmarks/vbench2.md#examples).

For a lightweight 17-video check, copy the config and set `benchmark.options.test_diversity: false` alongside `--test` (this skips the Diversity dimension as well as Creativity and `Total_Score` aggregation).

## Concurrency, Rate Limiting, and Resume

The following options belong under `model.options`:

| Option | Default / Meaning |
|---|---|
| `concurrency` | `1`: number of concurrent tasks (including polling and downloading) |
| `submit_interval_seconds` | `5` seconds: minimum POST interval shared across all workers |
| `max_new_tasks` | Unlimited: budget of newly submitted tasks in this run (`0` recovers accepted tasks only) |
| `request_timeout_seconds` | `120`: timeout per HTTP request |
| `poll_interval_seconds` | `10`: status polling interval per task |
| `poll_timeout_seconds` | `1800`: total polling deadline for this run |
| `retry_interval_seconds` / `max_retries` | `30` seconds / `5` retries (excluding the initial request) |
| `cache_dir` | Default `output_dir/.state/seedance25`: stores task receipts |
| `retry_failed_samples` | `false`: continue remaining tasks on ordinary per-sample errors and backfill on resume |
| `retry_unknown_submissions` | `false`: whether resume may re-submit ambiguous submissions lacking a task ID |
| `continue_on_submission_timeout` | `false`: continue remaining samples when a submission times out |
| `skip_timeouts` | `false`: whether to persist explicit timeouts as scoring exclusions |

- Every task receipt is file-locked to prevent multiple processes from operating on the same task concurrently. Re-running with the receipt directory intact automatically reuses completed videos, resumes in-flight tasks, and skips recorded explicit exclusions.
- **With `retry_failed_samples: true`**: Per-sample network/timeout/HTTP/generation/download failures are logged as `retry_on_resume` while other samples continue, exiting with an incomplete status at the end of the run. Subsequent resumes backfill only unfinished items (terminal non-moderation failures back up old receipts to `operation.failed-*.json` before re-submitting, which may incur additional charges, while confirmed moderation rejections are always permanently skipped).
- **Overload retries**: GET and download requests retry on network errors, 429, and 5xx. POST retries only on 429, plus explicit overload 503 responses (`system_memory_overloaded` / `system_cpu_overloaded` / `system_disk_overloaded`) when routing through a `/v1`-compatible gateway.
- **Ambiguous submission risk**: A submission without a task ID may already have been billed server-side. `retry_unknown_submissions` is off by default. When explicitly enabled, resume backs up the old receipt as `operation.unknown-*.json` before re-submitting (subject to `max_new_tasks` and concurrency limits).
- Downloads write to a temporary file and pass full video decoding validation before committing as MP4. Download failures retain the task ID.

## Content Moderation Rejections and Scoring Notes

Following the [official error code reference](https://docs.volcengine.com/docs/ark/error-codes?lang=zh), the adapter recognizes only structured moderation rejections defined in `CONTENT_REJECTION_CODES` in `models/seedance2p5.py` (including likeness privacy and copyright restrictions), plus embedded official moderation codes/verbatim error sentences from `/v1` gateways—ordinary errors whose text merely mentions sensitive words are never misclassified as rejections.

- Moderation rejections are persisted with receipts and never re-submitted on resume. The evaluation stage scores the remaining succeeded samples without counting rejected samples in the denominator or assigning them zero scores.
- `metadata.generation_coverage` in `result.json` records counts of selected, scored, and rejected samples, coverage ratio, rejected IDs, error codes, and reasons. Timeout exclusions are recorded separately under `skipped_cases`.
- A successful `--skip-score` run means every sample has succeeded, been explicitly rejected by moderation, or been skipped on timeout per policy, and is ready for `--score-from` scoring. Ordinary unfinished samples must be completed before scoring.
