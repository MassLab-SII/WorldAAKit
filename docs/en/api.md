# Python API and Protocol Reference

Start integrations from the public `worldaakit` API, `worldaakit.protocols`, and your own backend.
`_engine` is internal to the framework and must not be imported by plugins. Below is an overview of entry points and object responsibilities. For full plugin examples, see [Adding a Model](adding-a-model.md) and [Adding a Benchmark](adding-a-benchmark.md).

## Running Evaluations in Python

```python
from worldaakit import EvaluationRunner

runner = EvaluationRunner(
    model="mock",
    benchmark="mock",
    output_dir="outputs/python-mock",
    benchmark_options={"limit": 1},
)
decision = runner.plan()
assert decision.status == "runnable"
scorecard = runner.run()
assert scorecard["success"]
assert scorecard["metrics"]["exact_match"] == 1.0
print(runner.run_dir)
```

Common constructor parameters:

| Parameter | Meaning |
|---|---|
| `model` / `benchmark` | Registered IDs (required) |
| `protocol` | Shared protocol name (auto-matched when omitted) |
| `display_name` | Optional label identifying a checkpoint or configuration in results |
| `endpoint` | Optional model endpoint name (auto-matched when omitted) |
| `model_options` / `benchmark_options` | Option mappings for each side |
| `parameters` | Explicit per-request user parameters |
| `output_dir` | Output and default history lookup root |
| `reuse_results` | Default `True` (set `False` to disable caching) |
| `stop_after` | Truncate execution after the specified stage |
| `predictions_from` | Reuse the model stage only from this historical directory |
| `registry` | Custom registry (defaults to auto-discovery) |

Methods are `plan()`, `setup()`, `doctor()`, and `run()`. `run()` returns a scorecard mapping, while full evaluation details are written to `result.json` inside the run directory. Direct Python API usage does not automatically load `.env` as the CLI does. Call `worldaakit.cli.load_env()` explicitly if needed. Configure logical roots via environment variables or `worldaakit.paths.configure(data_root=..., models_root=...)`.

## Suite API

```python
from worldaakit.suite import SuiteRunner, load_suite

config = load_suite("examples/mock/suite.yaml", test_mode=True)
runner = SuiteRunner(config)
report = runner.run()
assert report["success"]
print(report["cells"])
```

`load_suite(path, test_mode=False, registry=None)` resolves relative paths, variable expansion, model/benchmark matrices, and subsets.
`SuiteRunner` accepts `reuse_results`, `stop_after`, and `predictions_from`, exposing the same `plan`/`setup`/`doctor`/`run` methods.
See [`suite.py`](../../src/worldaakit/suite.py) for configuration objects and loading rules.

## Inspecting Registered Adapters

```python
from worldaakit.registry import Registry

registry = Registry.discover(strict=True)
model_type = registry.model("mock")
benchmark_type = registry.benchmark("mock")
print(model_type.spec().to_dict())
print(benchmark_type.spec().to_dict())
print(model_type.option_schema())
```

`Registry` discovers entry points without loading GPU weights during discovery. External plugins register via Python entry points as described in the integration guides, and must also be importable inside their target runtime environments.

## Adapter Lifecycle

| Class / Method | Responsibility |
|---|---|
| `ModelAdapter.start(context)` | Connect to a service or load the backend (call `super().start(context)` when overriding) |
| `ModelAdapter.predict(request)` | Single request, returning a port-name → value/Artifact mapping or `ArtifactBundle` |
| `ModelAdapter.predict_many(requests)` | Optional batched inference |
| `ModelAdapter.reset(session_id)` | Per-episode reset for stateful endpoints |
| `ModelAdapter.close()` | Release models and native services |
| `AsyncModelAdapter.submit/poll/collect` | Native async job submission, polling, and collection managed by the shared recovery driver |
| `BenchmarkAdapter.cases(context)` | Yield `Case` objects with unique IDs while keeping ground truth in `targets` |
| `BenchmarkAdapter.evaluate(cases, predictions, context)` | Return an `EvaluationResult` or metric mapping |
| `BenchmarkAdapter.turns(case, context)` | Yield per-turn inputs, receive model bundles, and return episode artifacts |
| `BenchmarkAdapter.rollout(case, model, context)` | Own the full episode loop for search, planning, simulation, or official harnesses |

Models must translate native outputs to their declared port semantics. Benchmarks never import models, inspect model names, or load evaluated checkpoints.
For concrete examples of multi-turn state, `Excluded`/`Deferred`, async `Operation`, and official harnesses, see the integration guides.

## Core Objects

| Public Object | Key Fields | Where Used |
|---|---|---|
| `Artifact` | `type_id`, inline `data` or file `uri`, `metadata`, digest | Input and output values |
| `Port` | Type, `semantic`, `required`/`multiple`, `schema`, `constraints` | Declaring capabilities and requirements |
| `Case` | `id`, `inputs`, private `targets`, `parameters`, `metadata` | Individual benchmark sample |
| `Request` | `case_id`, `endpoint`, `inputs`, `parameters`, `outputs`, `turn` | Request passed to model (excludes `targets`) |
| `ArtifactBundle` | `case_id`, named `outputs`, `metadata`/`provenance` | Prediction or episode artifact bundle |
| `Endpoint` | `protocol`, inputs/outputs, parameters, `constraints`, `stateful` | Single capability of a model |
| `EvaluationResult` | `metrics`, `samples`, `artifacts`, `metadata` | Benchmark evaluation result |
| `Operation` | `id`, `state`, `submitted_at`, `metadata` | Submitting and resuming async API tasks |
| `Option` | Type, `default`, `path`, `scope`, `required`, `description` | User configuration declaration |
| `Runtime` | Environment, dependencies, pinned sources, assets, execution topology | Execution declaration for a model or benchmark |
| `Protocol` | Global name, inputs/outputs, execution semantics, optional flags | Shared contract between models and benchmarks |

`Artifact.value("core.text", "hello")` wraps an inline value, while `Artifact.file("core.video", path)` wraps a file.
When a model returns a `Path` directly, the framework converts and records it according to the declared port, and target types and data shapes must match.
Source entry points: [`contracts`](../../src/worldaakit/contracts), [`options.py`](../../src/worldaakit/options.py), [`runtime.py`](../../src/worldaakit/runtime.py).

## Shared Protocols

`?` denotes optional and `[]` denotes multiple. Authoritative port schemas live in [`protocols`](../../src/worldaakit/protocols/__init__.py).

| Constant | Protocol | Input → Output |
|---|---|---|
| `GENERATION_TEXT_TO_IMAGE` | `generation.text_to_image` | `prompt` → `image` |
| `GENERATION_TEXT_TO_VIDEO` | `generation.text_to_video` | `prompt` → `video` |
| `GENERATION_IMAGE_TEXT_TO_VIDEO` | `generation.image_text_to_video` | `image` + `prompt` → `video` |
| `GENERATION_ACTION_TO_VIDEO` | `generation.action_to_video` | `image` + `{space, steps}` + `prompt?` → `video` |
| `GENERATION_CAMERA_TO_VIDEO` | `generation.camera_to_video` | `image` + `camera` + `prompt?` → `video` |
| `GENERATION_IMAGE_TEXT_TO_IMAGE` | `generation.image_text_to_image` | `image` + `instruction` + `references[]?` → `image` |
| `GENERATION_VIDEO_TEXT_TO_VIDEO` | `generation.video_text_to_video` | `video` + `instruction` → `video` |
| `GENERATION_VIDEO_TEXT_REFERENCE_TO_VIDEO` | `generation.video_text_reference_to_video` | `video` + `instruction` + `references[]` → `video` |
| `GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT` | `generation.worldolympiad.chunked_rollout` | `chunks` → `video` + `timestamps` |
| `CHAT` | `chat` | Ordered messages & media → assistant message (tools, usage, etc. declared via flags) |
| `SERVICE_OPENAI_CHAT_COMPLETIONS` | `service.openai_chat_completions` | Official harness calls an OpenAI-compatible service directly |

Robotics protocols are named `robot.<environment>.<action>`. Models and benchmarks reference the same observation, action, and execution semantics definition. See the [Built-in Catalog](catalog.md) for the complete list.

## RunContext: What Adapters Can Do at Runtime

| API | Purpose |
|---|---|
| `context.work_dir` | Working directory for the active adapter / episode |
| `context.output_path(request, filename)` | Generate an output path for a given request |
| `context.child(path)` | Child context with an isolated working directory |
| `context.state_dir(name)` | Cross-run persistent state directory under the output root |
| `context.protocol` | Name of the currently bound protocol |
| `context.log(message)` | Write a runtime log entry |
| `context.report_progress(completed, total, ...)` | Report cumulative progress (distinguish shards with `source`) |
| `context.call(function, payload, runtime=...)` | Run a scoring function inside a declared environment |
| `context.command(argv, runtime=..., python=...)` | Execute a native CLI |
| `context.start_process(...)` | Launch a lifecycle-managed backend process |

The evaluated model handle is invoked via `invoke(inputs, parameters=..., turn=...)` and `invoke_many(...)`, and endpoint metadata can be inspected via `model.endpoint`. `model.serve()` exposes a local channel for native harnesses, connected from clients via `worldaakit.api.channel.connect(url)`. See [`context.py`](../../src/worldaakit/context.py) for full signatures.

## Principles for Declaring Runtime and Option

Declare environments, imports, pinned sources, assets, and execution topology uniformly in `Runtime` so plugins never reimplement worker scheduling.
Model options enter `predict` identity by default, and benchmark options enter `cases` identity by default. Use `scope="evaluate"` for scoring-only options and `scope="runtime"` for placement/performance-only options.

Bump adapter `version` whenever result-affecting behavior changes. See [Core Concepts](concepts.md) for general constraints, stage caching, and output evidence.
