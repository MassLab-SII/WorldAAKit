# Adding a Benchmark

A benchmark entry point is a module at `src/worldaakit/benchmarks/<name>.py`, where any public adapter classes declared are auto-discovered. A single module may declare multiple IDs or evaluation profiles. Official scoring code, harness clients, patches, task manifests, and data assets live in `benchmarks/_backends/<name>/` (shared across a family, e.g., `libero*.py` shares `_backends/libero/`), and utilities shared across multiple benchmarks live in `benchmarks/_shared/`. No changes to registries, source lists, or core execution code are needed. A benchmark owns its samples, evaluation protocol, official harness, interaction loop, and scoring. It interacts with models strictly through ports and semantics ([Data Contracts](concepts.md#data-contracts)) via the unified model handle—never importing models, loading model weights, or branching on model names (enforced by `tests/core/test_layering.py`). Keep module top levels lightweight (no GPU imports at import time).

Add a run guide under `docs/{en,zh}/benchmarks/` documenting the exact sub-protocol executed. Tasks listed on WorldAA follow the official catalog classification, and multiple entry points for the same benchmark can be documented in separate sections of one guide (e.g., World-in-World is listed under T3 with recognition, question answering, navigation, and manipulation shown as subtasks). Benchmarks not yet listed on the WorldAA website are grouped under "Framework Extensions" by purpose and tagged with their T-track once listed. [Benchmark Guides Index](benchmarks/README.md#browse-by-track) · [WorldAA Catalog](https://worldaa.sii.sh.cn/catalog)

Once listed on the website, declare `massworld_entry` (the official catalog entry name) on the adapter and include the corresponding T-track tag in `tags`. Multiple implementations can inherit both fields from a benchmark-specific base class. Framework extensions set only purpose tags. Run `worldaakit catalog docs` to regenerate the built-in catalog.

Before coding, verify official inputs, private ground truth, splits, repetition counts, seeds, prompts, scoring formulas, and units, and pin the dataset version. Bump `version` whenever scoring semantics change. Start from a scaffold:

```bash
worldaakit new benchmark my-understanding --protocol chat           # T1, writes benchmarks/my_understanding.py
worldaakit new benchmark my-bench --protocol TEXT_TO_VIDEO --judge   # Generative with built-in judge backend
worldaakit new benchmark my-sim --harness                       # Official harness: HarnessBenchmark scaffold
```

The `--judge` command above creates `benchmarks/my_bench.py` and a private `benchmarks/_backends/my_bench/judge.py`. The entry reads a private `rubric` from each row of `cases.json`. Edit the generated `judge.py` to customize Qwen3-VL inference, the prompt and YES/NO parsing independently of other benchmarks.

With `--output`, the `_backends/` directory sits next to the entry file. Its subdirectory name comes from the benchmark ID. If either file already exists, the command stops without overwriting it.

## Minimal Example

```python
from worldaakit import BenchmarkAdapter
from worldaakit.protocols import CHAT

class PhysicsUnderstanding(BenchmarkAdapter):
    id = "physics-understanding"
    protocol = CHAT.flags("image")
    outputs = {"message": CHAT.outputs["message"]}
    targets = {"answer": "core.text"}

    def cases(self, context):
        for row in self.apply_limit(self.dataset):
            content = [{"type": "image_url", "image_url": {"url": "image:0"}},
                       {"type": "text", "text": row["question"]}]
            yield self.case(row["id"], inputs={"messages": [{"role": "user", "content": content}],
                                               "images": [row["image"]]}, targets={"answer": row["answer"]})

    def evaluate(self, cases, predictions, context):
        correct = [p.outputs["message"].data["content"] == c.targets["answer"].data
                   for c, p in zip(cases, predictions, strict=True)]
        return {"accuracy": sum(correct) / len(correct)}
```

Each protocol declares exactly what samples send. Declare `multi_image` and `interleaved` when text alternates with multiple images, and `frame_labels` when expanded video frames carry timestamp labels. Option-dependent requirements can be expressed through `spec_for_options()`.

## Paths and Options

- `options` declares user-configurable options, and undeclared options are rejected. Declare paths with `Option(path=True, default="$WORLDAAKIT_DATA/...")` and read them via `self.path("data")`: explicit user values take precedence over defaults, and missing paths raise an error naming the expected location. `$WORLDAAKIT_DATA` maps to `WORLDAAKIT_DATA` (or `--data-root`), and `$WORLDAAKIT_MODELS` maps to `WORLDAAKIT_MODELS`. Keep raw datasets read-only.
- Option `scope` controls cache identity. By default, `cases` changes samples and recomputes everything downstream. `scope="evaluate"` (scoring settings) re-runs only scoring without regenerating predictions, and `scope="runtime"` (ports, memory utilization, etc.) affects placement or speed only and does not enter cache identity. Judge options affect only the evaluation stage.
- Common options (`environment`, `gpu`, `limit`, timeouts, concurrency) are declared by the framework and should not be duplicated.
- Use `Option(str, choices=("full", "small"))` for allowed values and `Option(int, minimum=1, maximum=100)` for inclusive integer bounds.
- `runtime = Runtime(...)` describes the **scoring** environment (conda env, binaries, data assets), using the same schema as in [Adding a Model](adding-a-model.md#isolated-environments-and-multi-gpu). Judge checkpoints and environments are declared by the judge itself. `cases()` checks the files it reads directly so scoring-only nodes do not need raw input datasets.

## Isolated Environments for Official Harnesses

Use `Runtime(isolate=False)` to keep the adapter in the core process while invoking official programs via `context.command()`.
The official environment installs only its own dependencies, supports Python 3.9, and its entry scripts never import WorldAAKit.

```python
from worldaakit import BenchmarkAdapter, Runtime


class OfficialBenchmark(BenchmarkAdapter):
    runtime = Runtime(environment="official-eval", isolate=False, imports=("official_scorer",))

    # Called inside evaluate() or rollout(); entry is the absolute path to the official script.
    def run_official(self, context, entry, predictions_path, workspace):
        context.command([str(entry), "--predictions", str(predictions_path)],
                        runtime=self.runtime_id, python=True, cwd=workspace, name="official-score")
```

Users select the environment via `options.environment`, and `imports` and `checks` inspect only official dependencies.
Extra source directories go in `Runtime.python_paths`, because external processes do not inherit the core process's `PYTHONPATH` by default.

Reuse official CLIs whenever available. If none exists, add a thin entry script in the backend exchanging inputs/outputs via JSON and files, and let the adapter parse results into an `EvaluationResult`. Deploy long-running components as separate services and connect by URL—see [World-in-World](benchmarks/world-in-world.md) for an example.

`context.call()` still executes through the framework worker, which requires Python ≥3.10 and WorldAAKit installed in the target environment.

## Judges

Keep each benchmark's default judge, prompts, media preprocessing, inference settings, retries and response parsing in `benchmarks/_backends/<name>/`. Benchmarks using the same checkpoint can then change their sampling and scoring rules independently. The framework manages sessions, concurrency and caching.

For example, the [WorldModelBench judge](../../src/worldaakit/benchmarks/_backends/worldmodelbench/judge.py) lists the default judge first in `SCORERS`, followed by the supported alternatives. The [benchmark entry](../../src/worldaakit/benchmarks/worldmodelbench.py) uses `scorers = judge.SCORERS` and calls its backend from `evaluate()`. The `benchmark.options.judge.model` setting accepts only IDs declared for that role.

```yaml
benchmarks:
  - id: worldmodelbench-i2v
    options:
      judge:
        model: vila-ewm-qwen2-1.5b
        options: {checkpoint: /models/vila-ewm}
```

## Optional Hooks

| Hook | Purpose |
|---|---|
| `case_files()` | Returns a mapping from names to paths for question/answer files that may change in place. The engine hashes file contents to validate cached samples. Immutable releases may instead be versioned via adapter `version`. |
| `case_requirements()` | Checks paths declared by `case_files()` by default. Add extra core `imports` or fixed data `paths` needed to construct cases. Scoring-only dependencies belong in `runtime`. |
| `test_options(options, sample_limit=8)` | Subset strategy for `--test` (grouped multi-sample tasks should preserve complete groups) |
| `scoring_exclusions(cases, unavailable)` | Succeeded samples that cannot be scored independently when peers in their group are missing (e.g., VBench2 Diversity) |
| `finalize_result(result)` | Pure, idempotent post-processing applied to both fresh and cached evaluations |
| `validate_case(case)` / `validate_prediction(bundle)` | Additional case or prediction checks |

When model generation failures are explicitly excluded (e.g., moderation rejections), the framework scores only succeeded samples and records coverage and reasons in `metadata.generation_coverage`. If all samples are excluded, no score is produced.

## Input Preprocessing

First determine ownership: preprocessing mandated by the official protocol (fixed resizing, cropping) belongs in `cases()` so every model consumes identical inputs. Requirements specific to one model stay in that model's adapter, while the benchmark keeps raw inputs. `Port.constraints` declares compatibility only and never auto-resizes. Any preprocessing option that alters samples keeps the default `cases` scope and is recorded in sample metadata.

## Multi-Turn Interaction: Games, Simulation, and Chunked Long Video

A multi-turn protocol is a conversation between benchmark and model where the benchmark speaks first and last. Implementing a `turns(case, context)` generator compiles the plan to `cases → rollout → evaluate`. The model still implements `predict(request)` called once per turn with 0-based `request.turn` (`None` for single-shot benchmarks).

```python
from worldaakit import Artifact, BenchmarkAdapter


class CounterBenchmark(BenchmarkAdapter):
    id = "counter"
    version = "1"
    protocol = "control.counter"
    inputs = {"observation": "core.state"}
    outputs = {"action": {"type": "core.action", "schema": {"enum": [0, 1]}}}
    rollout_outputs = {"reached": "core.number?"}      # Episode artifacts; episode_trace is added automatically

    def cases(self, context):
        yield self.case("episode-0", inputs={"observation": 0}, parameters={"horizon": 10})

    def turns(self, case, context):
        position = case.inputs["observation"].data
        while position < 3:
            action = yield {"observation": Artifact.value("core.state", position)}
            position += action.outputs["action"].data
        return {"reached": position}

    def evaluate(self, cases, predictions, context):
        traces = [bundle.outputs["episode_trace"] for bundle in predictions]
        return {"success": sum(trace.metadata["terminated"] for trace in traces) / len(cases)}
```

- `yield` inputs named by the benchmark's input ports, and the received `ArtifactBundle` uses the benchmark's output port names. The framework remaps names according to the binding, builds `Request`, and validates actions against port schemas (invalid actions fail before reaching the benchmark).
- The `return` mapping produces episode-level scoring artifacts declared in `rollout_outputs`, while returning `None` yields only `episode_trace`.
- Reaching `case.parameters["horizon"]` or option `max_turns` closes the generator and marks the episode truncated. Closed generators cannot return values, so truncatable outputs should be optional (`core.number?`). Always clean up simulators in a `finally` block—it runs on failure, cancellation, and truncation.
- `context.endpoint` exposes the bound model endpoint so benchmarks can chunk control sequences according to `context.endpoint.constraints` (e.g., `max_frames`).
- Stateful endpoints (`stateful=True`) receive `reset(session_id)` at the start of every episode.
- Resume: stateless endpoints resume turn-by-turn (identical case, turn, inputs, parameters, and binding skip model calls), whereas stateful endpoints reuse only complete episodes.
- Isolated simulation: declare `runtime = Runtime(environment=...)` to execute `turns` inside that environment.
- The `lanes` option parallelizes across episodes, giving each lane an isolated working directory (`context.child`).
- When the benchmark owns the full episode loop (planning, search, official solvers), override `rollout(case, model, context) -> ArtifactBundle`: `model` is the framework handle (`Model` protocol: `invoke(inputs, turn=..., parameters=...)`, `reset`, `endpoint`), as in [World-in-World](../../src/worldaakit/benchmarks/world_in_world.py), which attaches the evaluated model to the official solver's world-model port.

## Official Harnesses

```python
from worldaakit.harness import HarnessBenchmark
from worldaakit.protocols import ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT

class MySimulation(HarnessBenchmark):
    id = "my-simulation"
    protocols = (ROBOT_ROBODOJO_JOINT, ROBOT_ROBODOJO_EEF)
```

RoboDojo uses `implementation_for(protocol)` to dispatch between policy execution and the RoboProbe chat controller. Joint and end-effector policies share the execution loop while specifying their respective action types. All three routes share tasks, simulation, and `evaluate()`, recording the actual controller, execution budget, and coverage in results ([RoboDojo entry point](../../src/worldaakit/benchmarks/robodojo.py)).

## Discovery and Verification

The registry recursively discovers adapter classes under `benchmarks/` that define their own `id`, skipping modules and directories prefixed with `_`. IDs must be unique.
External packages register via entry points and are auto-discovered once installed:

```toml
[project.entry-points."worldaakit.benchmarks"]
physics-understanding = "my_package.benchmark:PhysicsUnderstanding"
```

```bash
worldaakit catalog show --benchmark physics-understanding
worldaakit plan --model openai-chat --benchmark physics-understanding --model-option model=gpt-5
worldaakit run --model cosmos3-edge --benchmark physics-understanding --benchmark-option limit=2
worldaakit catalog docs        # Update docs/{en,zh}/catalog.md (built-in catalog)
```

Acceptance checks should cover valid and invalid bindings, missing inputs, parity with official scoring, grouping and coverage, dependency checks, and recovery of valid artifacts after failure or cancellation. Validate the full path on a real GPU, live API, or full split before publishing results.
