"""Run the pinned World-in-World solver and evaluator around a served world model."""
from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
import os
from pathlib import Path
from typing import ClassVar

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.contracts import Artifact, ArtifactBundle, EvaluationResult
from worldaakit.io import read_jsonl, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import Runtime, gpu_ids
from worldaakit.sources import link_asset

from . import EVALUATOR_ENTRY, PATCHES, results
from .bridge import FRAME_COUNT, FRAME_SIZE, WorldModelBridge


SOURCE = {"id": "world-in-world", "url": "https://github.com/ningxinhu52-maker/world-in-world.git",
          "revision": "9d01cb70b519a68e51dde235f269d1e9bda9e671",
          "patches": [PATCHES / "world-in-world.patch"],
          "submodules": {
              "downstream/world-in-world-manip/wiw_manip/envs/PyRep": {
                  "url": "https://github.com/stepjam/PyRep.git",
                  "revision": "8f420be8064b1970aae18a9cfbc978dfb15747ef",
              }
          }}
PIN = SOURCE["revision"]
VLM = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"  # downstream/scripts/init_solvers.sh
WORLD_MODEL_NAME = "worldaakit"  # request_model_name the solver sends to the bridge
GENERATION = {"seed": 42}  # every pinned world-model server seeds its generator with 42
# Not needed at run time; everything else in the pinned tree is importable by the solvers.
UNUSED_SOURCE = ("FTsvd", "docs", "assets", "tests")


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class _WorldInWorld(BenchmarkAdapter):
    protocol = IMAGE_TEXT_TO_VIDEO
    bridge_type = WorldModelBridge
    rollout_outputs = {"summary": "core.json", "episodes": "core.json", "world_model_calls": "core.json"}
    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/world-in-world'),
        'habitat_source_root': Option(path=True, scope='runtime',
                                      description='Existing Habitat-Lab checkout containing habitat-lab/ and habitat-baselines/'),
        'vllm_hosts': Option(scope='runtime'),
        'solver_timeout_seconds': Option(scope='runtime'),
        'evaluator_timeout_seconds': Option(scope='runtime'),
        'answerer_model': Option(scope='evaluate'),
        'frame_size': Option(scope='evaluate'),
        'planner_model': Option(scope='evaluate'),
        'solver_args': Option(scope='evaluate'),
    }
    metadata = {"upstream": "https://github.com/World-In-World/world-in-world", "source_commit": PIN}

    @property
    @abstractmethod
    def task(self) -> str:  # the pinned task name; set as a class attribute by each benchmark
        raise NotImplementedError

    task_type: ClassVar[str] = "navigation"
    official_episodes: ClassVar[int | None] = None
    metric_keys: ClassVar[tuple[str, ...]]
    data_paths: ClassVar[tuple[str, ...]] = ()
    runtime: ClassVar[Runtime] = Runtime(environment="worldaakit-world-in-world", isolate=False,
                                        sources=(SOURCE,), gpus="0",
                                        imports=("habitat", "habitat_baselines", "habitat_sim", "torch", "cv2",
                                                 "numpy", "openai", "PIL"))
    excluded_source: ClassVar[tuple[str, ...]] = UNUSED_SOURCE + ("downstream/world-in-world-manip",)
    # Arguments the benchmark owns; the pinned solver would otherwise accept them again.
    reserved_solver_args: ClassVar[frozenset[str]] = frozenset({
        "--exp_id", "--worker_num", "--vllm_host", "--WM_host", "--use_WM", "--world_model_type",
        "--world_model_name", "--answerer_model", "--planner_model", "--eval_model", "--sam2_host",
        "--grounding_sam2_host", "--episode_index_first", "--episode_index_last",
        "--defer_official_eval", "--api_key", "--log_output_dir",
    })

    def __init__(self, options=None):
        super().__init__(options)
        for value in self.options.get("solver_args", ()):
            if str(value).split("=", 1)[0] in self.reserved_solver_args:
                raise ValueError(f"{self.id}: solver_args cannot set {value!r}; it is a benchmark option")
        if self.options.get("limit") is not None:
            positive_int(self.options["limit"], "limit")
        size = self.options.get("frame_size", FRAME_SIZE)
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(type(value) is not int or value < 16 for value in size)):
            raise ValueError(f"{self.id}: frame_size must be [width, height] in pixels")
        positive_int(self.options.get("workers", 1), "workers")

    # ---- declarations -------------------------------------------------------------

    def runtime_for_run(self):
        runtime = self.runtime
        assets = [*runtime.assets, *(f"{{data}}/{name}" for name in self.data_paths)]
        habitat_root = self.options.get("habitat_source_root")
        if habitat_root:
            root = "{habitat_source_root}"
            assets.extend((f"{root}/habitat-lab", f"{root}/habitat-baselines"))
            runtime = replace(runtime,
                              python_paths=(*runtime.python_paths, f"{root}/habitat-lab",
                                            f"{root}/habitat-baselines"))
        return replace(runtime, assets=tuple(assets))

    def cases(self, context):
        del context
        last = self.options.get("limit")
        if last is not None and self.official_episodes is not None:
            last = min(last, self.official_episodes)
        yield self.case(f"{self.task.lower()}-episodes-0-{'all' if last is None else last}",
                        inputs={}, parameters=dict(GENERATION),
                        metadata={"task": self.task, "episode_index_first": 0, "episode_index_last": last,
                                  "official_episodes": self.official_episodes})

    # ---- the episode: solver + evaluator around the served world model --------------
    def rollout(self, case, model, context):
        workspace = self.materialize(context)
        exp_id = self.exp_id_for_case(case)
        parameters = model.endpoint.resolve_parameters(case.parameters, context.parameters)
        with self.bridge_type(model, case=case, parameters=parameters, task_type=self.task_type,
                              work_dir=context.work_dir,
                              frame_size=self.options.get("frame_size", FRAME_SIZE)) as bridge:
            try:
                self.run_solver(case, exp_id, workspace, bridge.address, context)
                self.run_evaluator(exp_id, workspace, context)
            except Exception as error:
                if bridge.error is not None:
                    raise RuntimeError(f"{self.id}: the world model failed while the solver ran: "
                                       f"{bridge.error}") from bridge.error
                raise error
        if bridge.error is not None:
            raise RuntimeError(f"{self.id}: the world model failed: {bridge.error}") from bridge.error
        summary, manifest = self.collect(exp_id, workspace, context)
        calls = context.work_dir / "world-in-world" / f"{self.task.lower()}-world-model-calls.json"
        write_json(calls, read_jsonl(bridge.log_path) if bridge.log_path.is_file() else [])
        return ArtifactBundle(
            case_id=case.id,
            outputs={"summary": Artifact.file("core.json", summary),
                     "episodes": Artifact.file("core.json", manifest),
                     "world_model_calls": Artifact.file("core.json", calls)},
            provenance={"source_commit": PIN, "solver": self.solver_name, "world_model": bridge.model_identity,
                        "world_model_calls": bridge.calls, "frame_count": FRAME_COUNT,
                        "frame_size": list(bridge.frame_size), "parameters": parameters,
                        "instruments": self.instruments()},
        )

    def exp_id_for_case(self, case):
        return f"worldaakit-{case.id}"

    def materialize(self, context):
        workspace = self.source_view(SOURCE["id"], context.work_dir / "backend" / SOURCE["id"], exclude=self.excluded_source)
        if self.data_paths:
            link_asset(workspace / "data", self.path("data"))
        return workspace

    @property
    def solver_name(self):
        return f"downstream.solver_{self.task}"

    def hosts(self, name):
        value = self.options.get(name)
        values = value.split(",") if isinstance(value, str) else list(value or ())
        values = [str(item).strip() for item in values if str(item).strip()]
        if not values:
            raise ValueError(f"{self.id} requires option {name!r}: host:port of that running service")
        return values

    def host(self, name):
        values = self.hosts(name)
        if len(values) != 1:
            raise ValueError(f"{self.id}: option {name!r} names exactly one host:port")
        return values[0]

    def instruments(self):
        return {"planner_model": str(self.options.get("planner_model", VLM)),
                "answerer_model": str(self.options.get("answerer_model", VLM))}

    def task_arguments(self):
        return []

    def solver_command(self, case, exp_id, workspace, world_model):
        del workspace
        instruments = self.instruments()
        argv = ["-u", "-m", self.solver_name, "--exp_id", exp_id,
                "--worker_num", str(self.options.get("workers", 1)),
                "--vllm_host", *self.hosts("vllm_hosts"),
                "--WM_host", world_model, "--use_WM", "--world_model_type", "text",
                "--world_model_name", WORLD_MODEL_NAME,
                "--planner_model", instruments["planner_model"],
                "--answerer_model", instruments["answerer_model"],
                *self.task_arguments()]
        first, last = case.metadata["episode_index_first"], case.metadata["episode_index_last"]
        if first:
            argv += ["--episode_index_first", str(first)]
        if last is not None:
            argv += ["--episode_index_last", str(last)]
        return argv + [str(value) for value in self.options.get("solver_args", ())]

    def environment(self, workspace):
        roots = [str(workspace)]
        habitat_root = self.options.get("habitat_source_root")
        if habitat_root:
            roots.extend((str(Path(habitat_root) / "habitat-lab"),
                          str(Path(habitat_root) / "habitat-baselines")))
        # The shared native evaluator imports ``openeqa`` for its LLM matching
        # helper even for AR and IGNav. Keep this source root available to every
        # official solver/evaluator subprocess, not only the A-EQA task.
        roots.append(str(workspace / "subtrees" / "open-eqa"))
        gpus = self.options.get("gpus", str(self.options["gpu"]) if "gpu" in self.options else self.runtime.gpus)
        return {"PYTHONPATH": os.pathsep.join(roots), "PYTHONUNBUFFERED": "1",
                "CUDA_VISIBLE_DEVICES": ",".join(gpu_ids(gpus))}

    def run_solver(self, case, exp_id, workspace, world_model, context):
        context.command(self.solver_command(case, exp_id, workspace, world_model), runtime=self.runtime_id,
                        python=True, cwd=workspace, environment=self.environment(workspace),
                        name=f"{self.id}-solver", timeout_seconds=self.options.get("solver_timeout_seconds"))

    def evaluator_command(self, exp_id):
        return [str(EVALUATOR_ENTRY), "--task", self.task, "--exp-id", exp_id]

    def evaluator_identity(self):
        return {"evaluator": "downstream/evaluator.py"}

    def run_evaluator(self, exp_id, workspace, context):
        context.command(self.evaluator_command(exp_id), runtime=self.runtime_id, python=True, cwd=workspace,
                        environment=self.environment(workspace), name=f"{self.id}-evaluator",
                        timeout_seconds=self.options.get("evaluator_timeout_seconds"))

    def state_dir(self, exp_id, workspace):
        return workspace / "downstream" / "states" / f"{self.task}_{exp_id}"

    def collect(self, exp_id, workspace, context):
        state = self.state_dir(exp_id, workspace)
        summary = state / "metrics.jsonl"
        if not summary.is_file() or summary.stat().st_size == 0:
            raise RuntimeError(f"{self.id}: the evaluator wrote no summary: {summary}")
        manifest = results.episode_manifest(state)
        results.check_navigation_summary(results.read_summary(summary), manifest, self.task)
        path = context.work_dir / "world-in-world" / f"{self.task.lower()}-episodes.json"
        write_json(path, {"task": self.task, "source_commit": PIN, "state_dir": str(state), "episodes": manifest})
        return summary, path

    # ---- scoring: the official summary, read not recomputed -------------------------
    def evaluate(self, cases, predictions, context):
        del context
        if len(cases) != 1 or len(predictions) != 1 or predictions[0].case_id != cases[0].id:
            raise ValueError(f"{self.id}: one completed solver run scores one case")
        case, prediction = cases[0], predictions[0]
        record = results.read_summary(prediction.outputs["summary"].uri)
        metrics = results.metrics(record, self.metric_keys, self.task)
        episodes = int(metrics[self.metric_keys[0]])
        complete = (case.metadata.get("episode_index_last") is None
                    and (self.official_episodes is None or episodes == self.official_episodes))
        if self.official_episodes:
            metrics["coverage"] = episodes / self.official_episodes
        provenance = prediction.provenance
        return EvaluationResult(
            metrics=metrics,
            samples=tuple(results.samples(record, self.task)),
            artifacts={name: prediction.outputs[name] for name in ("summary", "episodes", "world_model_calls")
                       if name in prediction.outputs},
            metadata={
                "task": self.task, "source_commit": PIN, "protocol_complete": complete,
                "claim_level": "reproduction" if complete else "diagnostic", "official_comparable": False,
                "episode_range": [case.metadata.get("episode_index_first", 0), case.metadata.get("episode_index_last")],
                "world_model": provenance.get("world_model"), "world_model_calls": provenance.get("world_model_calls"),
                "frame_count": provenance.get("frame_count", FRAME_COUNT), "frame_size": provenance.get("frame_size"),
                "generation_parameters": provenance.get("parameters"),
                "instruments": provenance.get("instruments", self.instruments()),
                **self.evaluator_identity(),
            },
        )
