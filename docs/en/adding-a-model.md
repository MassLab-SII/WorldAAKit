# Adding a Model

A model entry point is a module at `src/worldaakit/models/<name>.py`, where any public adapter classes declared are auto-discovered. Variants in the same model family belong in the same module (for example, `cosmos3.py` defines Nano, Super, and Edge, while `pi05.py` declares one ID implementing three robotics protocols). Private implementation details—inference code, servers, bundled upstream sources, patches, and data—go under `models/_backends/<name>/`, while shared base classes and API helpers live in `models/_shared/`. An entry point, its backend, and its dependency declarations form a self-contained unit that can be removed without affecting other plugins.

A model declares only what it consumes and produces—its [protocols and ports](concepts.md#data-contracts) along with the semantics of each value—and handles conversion between its native interface and the unified interface: loading weights, training-time preprocessing and normalization, inference, and output formatting all belong on the model side. A model never imports benchmarks, reads benchmark files or configs, or branches on benchmark names (enforced by `tests/core/test_layering.py`). Once implemented, an adapter automatically gains caching, resume, phased execution, and remote serving via `worldaakit serve` with no extra code.

Start fastest from a scaffold:

```bash
worldaakit new model my-image-model --protocol TEXT_TO_IMAGE    # Writes models/my_image_model.py
worldaakit new model my-vlm --protocol chat                     # Single-turn text; declare flags per media/tool support
worldaakit new model my-policy --harness                        # Embodied policy: port semantics + predict
```

The scaffold wires up ports, options, `Runtime`, and `predict` inputs/outputs according to the protocol. Pass `--output PATH` to target an external package outside this repository.

## Minimal Example

```python
from worldaakit import ModelAdapter, Option
from worldaakit.protocols import TEXT_TO_IMAGE


class MyImageModel(ModelAdapter):
    id = "my-image-model"
    version = "org/my-image-model@<revision>"   # Bump when code or weights affecting results change
    protocol = TEXT_TO_IMAGE                     # prompt → image
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/my-image-model")}

    def start(self, context):
        super().start(context)
        from my_backend import load               # Import heavy dependencies inside start()
        self.pipeline = load(self.path("checkpoint"))

    def predict(self, request):
        output = self.context.output_path(request, "image.png")
        self.pipeline(request.inputs["prompt"].data).save(output)
        return {"image": output}
```

- `predict()` returns a mapping from output port names to values: strings, numbers, and dicts become inline artifacts, and `Path` objects become file artifacts. Return an `ArtifactBundle` when attaching timings, usage, or provenance.
- For native batched inference, implement `predict_many(requests)` returning results aligned 1-to-1 with requests. Call `self.context.record_prediction(request, result)` as each sample completes so interrupted runs recompute only unfinished samples.
- Release resources in `close()`.

## Implementing Multiple Protocols

When several protocols share weights and an inference pipeline, select input conversion and output encoding per endpoint inside the model. Cosmos3's three routes handle first-frame inputs, frame counts, and output formats while sharing one Diffusers implementation ([Cosmos3 routes](../../src/worldaakit/models/_backends/cosmos3/routes.py)).

Single-capability models set `protocol = X`, while multi-capability models set `protocols = (X, Y)`. The framework sets `self.bound_protocol` before loading the model, which can be used to choose the backend and the `runtime_for_run()` environment. When each capability needs its own parameter schema, declare `endpoints = {"t2v": X.endpoint(parameters=...), ...}`.

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import GENERATION_IMAGE_TEXT_TO_VIDEO, GENERATION_TEXT_TO_VIDEO

class MyVideoModel(ModelAdapter):
    id = "my-video-model"
    protocols = (GENERATION_TEXT_TO_VIDEO, GENERATION_IMAGE_TEXT_TO_VIDEO)

    def predict(self, request):
        return {"video": self.pipeline.generate(request.inputs, request.parameters)}
```

Different checkpoints of the same architecture are selected via `model.options.checkpoint`. In suites, use `model.display_name` to distinguish configurations in reports. External plugin packages can publish custom `Protocol` definitions imported by both sides. Pass `--protocol my_package.contracts:MY_PROTOCOL` when scaffolding.

Camera-conditioned generative models can declare `camera_frame_counts` inside an endpoint's `constraints`, e.g., `{"first": 13, "step": 16}` accepting 13, 29, 45, … frames. Benchmarks with fixed trajectory lengths declare inputs via `inputs = CAMERA_TO_VIDEO.inputs_for_frames(num_frames)`. The planner validates both before loading the model and explains any frame-count mismatch.

## Paths, Options, and Versioning

- `options` declares user-configurable options, and undeclared options are rejected. Declare paths with `Option(path=True, default="$WORLDAAKIT_MODELS/...")` and read them via `self.path("checkpoint")`. Read other options via `self.option("name")`, where explicit user values override defaults. For `MediaModel` and `LocalChatModel`, if `version` is a Hugging Face repo ID, `checkpoint` defaults automatically to `$WORLDAAKIT_MODELS/<org>/<name>`.
- Options affecting results enter the cache identity, while options affecting only placement or speed must declare `Option(scope="runtime")`. Common options—GPU assignment, environment, timeouts, concurrency, `endpoint_url`—are declared centrally by the framework and should not be duplicated.
- `__init__` must only normalize and validate options without performing I/O. Defaults are part of the code, so bump `version` whenever defaults change.
- Secrets never enter options or parameters: options store only the environment variable name (`api_key_env`), and values are read from the environment (the CLI loads `.env` at startup).

## Isolated Environments and Multi-GPU

```python
from worldaakit import Runtime

runtime = Runtime(environment="my-model-env", imports=("torch", "my_backend"), assets=("{checkpoint}",), shard=True)
```

A `Runtime` answers two questions: which environment the code runs in, and what must exist there. `environment` sets the default conda environment name (overridden by the user's `environment` option with another conda name, directory, or interpreter path). `imports` and `checks` are verified in the target interpreter, and `assets` references path options (`{checkpoint}`, `{checkpoint}/config.json`). `sources` are commit-pinned repositories fetched by `setup` and referenced via `{source:name}` in `python_paths`, `import_roots`, `variables`, or `cwd`. Finally, `binaries` and `secrets` verify executables and environment variables.
Once an environment is declared, `start → predict/predict_many → close` runs inside a worker in that environment, initialized once per job or shard. `gpus`, `gpus_per_replica`, `shard`, and `launcher="torchrun"` specify topology, with GPUs provided via `gpus` / `gpus_per_worker`.
Option-dependent adjustments belong in `runtime_for_run()` using `dataclasses.replace`. `requirements_for_run()` and `execution` are derived by the framework and must not be overridden. The target environment needs WorldAAKit installed (`pip install -e .`, base dependencies only). Diffusers models can subclass `MediaModel` in `models/_shared/media.py`, define `runtime = replace(MediaModel.runtime, checks=...)`, and implement `_load_generator`.

## Closed-Source APIs

Synchronous, inexpensive endpoints can be called directly in `predict()`. Paid or long-running asynchronous APIs should subclass `AsyncModelAdapter`, implement `submit` / `poll` / `collect`, and use the shared HTTP client:

```python
from dataclasses import replace

from worldaakit import Artifact, ArtifactBundle, AsyncModelAdapter, Operation, Request
from worldaakit.api.http import HttpClient
from worldaakit.protocols import TEXT_TO_VIDEO


class MyVideoAPI(AsyncModelAdapter):
    id = "my-video-api"
    version = "provider-model-2026-10"
    protocol = TEXT_TO_VIDEO

    def start(self, context):
        super().start(context)
        self.http = HttpClient(self.options.get("base_url", "https://api.example.com/v1"),
                               api_key_env=self.options.get("api_key_env", "MY_API_KEY"))

    def submit(self, request):
        task = self.http.json("POST", "/videos", {"prompt": request.inputs["prompt"].data})
        return Operation(task["id"], metadata={"request": request.to_dict()})

    def poll(self, operation):
        task = self.http.json("GET", f"/videos/{operation.id}")
        state = {"succeeded": "completed", "failed": "failed"}.get(task["status"], "running")
        return replace(operation, state=state, metadata={**operation.metadata, "url": task.get("url")})

    def collect(self, operation):
        request = Request.from_dict(operation.metadata["request"])
        video = self.http.download(operation.metadata["url"], self.context.output_path(request, "video.mp4"))
        return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                              request_id=request.id)
```

`HttpClient` validates base URLs (HTTPS required for non-loopback hosts), disables redirect following, reads credentials from environment variables, redacts secrets from errors, and makes a single attempt per call—retry logic belongs to the adapter per provider policy. The shared driver persists intent before submission, stores receipts, enforces concurrency and new-task budgets (`concurrency`, `submit_interval_seconds`, `max_new_tasks`), and recovers accepted operations. It never re-submits when a submission outcome is ambiguous.

Failure classification has a single entry point, `classify(error, *, options=None)`, which must not perform I/O or instantiate models:

```python
from worldaakit import Deferred, Excluded
from worldaakit.api.driver import GenerationRejected

@classmethod
def classify(cls, error, *, options=None):
    if isinstance(error, GenerationRejected) and error.code == "DOCUMENTED_MODERATION_CODE":
        return Excluded(error.code, str(error))          # Permanently excluded; may reduce scoring denominator
    if isinstance(error, (TimeoutError, ConnectionError)):
        return Deferred(str(error))                      # Deferred to next run
    return super().classify(error, options=options)      # Otherwise fatal or base class policy
```

`Excluded(permanent=False)` marks a policy-dependent exclusion that can be revisited later. Rejections not recognized by the model default to `allow_scoring=False` and cannot silently shrink the scoring denominator. `validate_generation_request()` validates the full input batch before any paid request is sent. Adapters with an existing full receipt protocol (such as Seedance) may set `manages_submission_policy = True` and invoke the injected `submission_policy` before every POST.

## Chat and Visual Understanding

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import CHAT

class MyVLM(ModelAdapter):
    id = "my-vlm"
    protocol = CHAT.flags("image", "multi_image", "interleaved")

    def predict(self, request):
        text = self.backend.answer(request.inputs["messages"].data, request.inputs.get("images", ()))
        return {"message": {"role": "assistant", "content": text}}
```

Each media block references its artifact list via `image:0` or `video:0`. Preserve message order and tool-call IDs. Baseline `chat` capability must handle text-only requests. When adding capability flags, replay real requests exercising each added modality.

## Embodied Policies

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import ROBOT_LIBERO_OSC_POSE

class MyPolicy(ModelAdapter):
    id = "my-libero-policy"
    protocol = ROBOT_LIBERO_OSC_POSE

    def reset(self, session_id):
        self.policy.reset()

    def predict(self, request):
        return {"actions": self.policy.osc_actions(request.inputs)}
```

Handle native image orientation, training-time action representations, and gripper encodings inside the adapter. Here `actions` is a non-empty sequence of 7-DoF commands. New environments publish their own named protocols, and existing adapters participate by implementing them.

## Stateful Step-by-Step Models

Multi-turn interactive benchmarks (`turns()`) call `predict` once per turn with 0-based `request.turn` (`None` for single-shot benchmarks). Endpoints declaring `stateful: True` must implement `reset(session_id)`, called once at the start of each episode.

## Verification

```bash
worldaakit new model my-video-model --protocol TEXT_TO_VIDEO     # Scaffold is immediately discoverable and plannable
worldaakit catalog show --model my-video-model
worldaakit plan --model my-video-model --benchmark vbench2
worldaakit doctor --model my-video-model --benchmark vbench2
worldaakit run --model my-video-model --benchmark vbench2 --benchmark-option limit=2
```

External packages register via entry points:

```toml
[project.entry-points."worldaakit.models"]
my-image-model = "my_package.model:MyImageModel"
```

Verify that async models reuse receipts without duplicate submissions on resume, isolated models import cleanly inside their worker, and validate the full path on a real GPU or live API before publishing results.
