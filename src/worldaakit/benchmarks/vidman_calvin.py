"""VidMan's CALVIN ABC→D, driven by its pinned official evaluator."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from worldaakit.contracts import Artifact, EvaluationResult
from worldaakit.harness.benchmark import HarnessBenchmark, save_episode_results
from worldaakit.io import digest_file
from worldaakit.options import COMMON_BENCHMARK_OPTIONS, Option
from worldaakit.protocols.calvin_feedback import ROBOT_CALVIN_FEEDBACK
from worldaakit.protocols.robot import ROBOT_CALVIN_REL_EEF
from worldaakit.runtime import Runtime

from ._backends.vidman_calvin import (
    CALVIN,
    CHAIN_LENGTH,
    MAX_STEPS,
    POPULATION,
    VIDMAN,
    integer,
    native,
    sequence_manifest,
)
from ._backends.vidman_calvin.results import aggregate, parse_result, policy_fingerprint


class VidManCalvin(HarnessBenchmark):
    id = "vidman-calvin"
    name = "VidMan CALVIN ABC→D (five-task chains)"
    protocol = ROBOT_CALVIN_REL_EEF
    case_inputs: ClassVar = {"scenario": "robot.scenario"}
    rollout_outputs: ClassVar = {
        "episodes": "robot.episode_records",
        "trace": "robot.episode_trace",
    }
    massworld_entry = "VidMan"
    tags = ("T4", "robotics", "closed-loop", "calvin", "vidman", "pybullet")
    metadata: ClassVar = {
        "upstream": "https://github.com/jirufengyu/VidMan",
        "official_sequences": POPULATION,
        "tasks_per_sequence": 5,
        "split": "ABC→D",
        "oxe_evaluator": "not published in pinned release",
    }
    options: ClassVar = {
        "limit": replace(COMMON_BENCHMARK_OPTIONS["limit"], default=POPULATION, maximum=POPULATION),
        "shard_size": Option(
            default=10, description="complete instruction chains per native task"
        ),
        "max_steps": Option(
            default=MAX_STEPS,
            description="steps per subtask; shorter runs are diagnostic",
        ),
        "egl_device": Option(
            description="explicit EGL device index; otherwise map the assigned GPU"
        ),
    }
    runtime = Runtime(
        environment="worldaakit-calvin",
        sources=(VIDMAN, CALVIN),
        imports=(
            "numpy",
            "PIL",
            "hydra",
            "omegaconf",
            "pybullet",
            "calvin_env.envs.play_table_env",
            "pyhash",
        ),
        checks=(
            "import numpy; assert numpy.__version__ == '1.26.3', 'VidMan sequence generation requires numpy==1.26.3'",
        ),
        python_paths=(
            "{source:calvin-vidman}/calvin_models",
            "{source:calvin-vidman}/calvin_env",
        ),
        import_roots={
            "calvin_agent": "{source:calvin-vidman}/calvin_models/calvin_agent",
            "calvin_env": "{source:calvin-vidman}/calvin_env/calvin_env",
        },
        assets=(
            "{source:vidman-calvin-client}/fake_dataset/validation/.hydra/merged_config.yaml",
            "{source:calvin-vidman}/calvin_env/data",
        ),
        variables={"CALVIN_ROOT": "{source:calvin-vidman}"},
    )

    def __init__(self, options=None):
        super().__init__(options)
        self.shard_size = integer(
            self.options.get("shard_size", 10), "shard_size", maximum=POPULATION
        )
        self.max_steps = integer(
            self.options.get("max_steps", MAX_STEPS), "max_steps", maximum=MAX_STEPS
        )
        if self.options.get("egl_device") is not None:
            integer(self.options["egl_device"], "egl_device", minimum=0)

    def task_definitions(self):
        count = self.option("limit")
        width = self.shard_size
        return {
            f"chains-{first:04d}-{min(first + width, count):04d}": {
                "first": first,
                "last": min(first + width, count),
                "episodes": min(width, count - first),
                "max_steps": self.max_steps,
            }
            for first in range(0, count, width)
        }

    def materialize(self, context):
        # Sources are framework-prepared, checked pins; no evaluator is patched.
        return self.source_path(CALVIN["id"])

    def _case(self, name, info):
        manifest = sequence_manifest()
        return self.case(
            name,
            inputs={
                "scenario": {
                    "task": name,
                    **info,
                    "sequences": manifest[info["first"] : info["last"]],
                }
            },
            metadata=info,
        )

    def rollout(self, case, model, context):
        if model.endpoint.kind != "call":
            raise ValueError(
                "VidMan/CALVIN requires a call endpoint with declared observation "
                "and action ports; wrap a remote policy in a ModelAdapter"
            )
        return super().rollout(case, model, context)

    def _attempt(self, case, model, context):
        bundle = super()._attempt(case, model, context)
        trace = Path(bundle.provenance["attempt"]) / "trace.zip"
        if not trace.is_file():
            raise ValueError("CALVIN native process did not persist its step trace")
        artifact = Artifact(
            "robot.episode_trace",
            uri=str(trace),
            mime_type="application/zip",
            sha256=digest_file(trace),
            size_bytes=trace.stat().st_size,
            metadata={"schema_version": "worldaakit.vidman-calvin.trace/v1"},
        )
        return replace(bundle, outputs={**bundle.outputs, "trace": artifact})

    def execute_task(
        self, case, service, workspace, attempt_dir, context, timeout_seconds
    ):
        root = self.source_path(VIDMAN["id"])
        request = {
            "definition": dict(case.metadata),
            "case_id": case.id,
            "calvin_root": str(workspace),
            "vidman_root": str(root),
            "policy": service["url"],
            "cuda_device": int(self.model_gpu()),
            "egl_device": self.options.get("egl_device"),
            "output": str(attempt_dir / "result.json"),
            "trace": str(attempt_dir / "trace.zip"),
        }
        environment = {
            "PYTHONPATH": os.pathsep.join(
                (str(workspace / "calvin_models"), str(workspace / "calvin_env"))
            ),
            "CALVIN_ROOT": str(workspace),
            "PYOPENGL_PLATFORM": "egl",
            "PYTHONUNBUFFERED": "1",
        }
        context.call(
            native.run,
            request,
            with_context=True,
            runtime=self.runtime_id,
            cwd=workspace,
            environment=environment,
            timeout_seconds=timeout_seconds,
            name="calvin-" + case.id,
            native_record=attempt_dir / "simulator_imports.json",
        )
        raw = attempt_dir / "result.json"
        result = parse_result(raw, definition=case.metadata)
        identity = service.get("model") or {}
        if policy_fingerprint(result["policy"]) != policy_fingerprint(identity):
            raise ValueError("CALVIN result belongs to another model")
        return raw

    def validate_result(self, path, case):
        return parse_result(path, definition=case.metadata)["episode_records"]

    def evaluate(self, cases, predictions, context):
        if not cases:
            raise ValueError("CALVIN evaluation requires at least one selected shard")
        by_id = {bundle.case_id: bundle for bundle in predictions}
        if len(by_id) != len(predictions) or set(by_id) != {case.id for case in cases}:
            raise ValueError(
                "CALVIN predictions must cover every selected shard exactly once"
            )
        values = [
            parse_result(
                by_id[case.id].outputs["episodes"].uri, definition=case.metadata
            )
            for case in cases
        ]
        if len({value["sequence_manifest_sha256"] for value in values}) != 1:
            raise ValueError(
                "CALVIN shards were generated from different sequence populations"
            )
        if any(
            value["source_sha256"] != values[0]["source_sha256"] for value in values
        ):
            raise ValueError(
                "CALVIN shards used different evaluator/configuration sources"
            )
        if len({policy_fingerprint(value["policy"]) for value in values}) != 1:
            raise ValueError(
                "CALVIN shards belong to different models or versions/weights/options"
            )
        rows = [row for value in values for row in value["episode_records"]]
        metrics = aggregate(rows)
        complete = {row["sequence_index"] for row in rows} == set(
            range(POPULATION)
        ) and all(case.metadata["max_steps"] == MAX_STEPS for case in cases)
        metadata = {
            "protocol_complete": complete,
            "official_comparable": False,
            "claim_level": "reproduction_candidate" if complete else "diagnostic",
            "claim_limitations": [
                "runtime/model parity and training data provenance need separate verification",
                "stochastic policy trajectories across shards/lanes have not been qualified",
            ],
            "schema_version": "worldaakit.vidman-calvin.summary/v1",
            "policy": values[0]["policy"],
            "execution_mode": "interactive_episode",
            "metric_version": "calvin-chain-prefix/v1",
            "expected_sequences": POPULATION,
            "missing_sequences": POPULATION - len(rows),
            "duplicate_sequences": 0,
            "invalid_sequences": 0,
            "excluded_sequences": 0,
            "failed_chains": sum(row["completed"] < CHAIN_LENGTH for row in rows),
            "observed_sequences": len(rows),
            "coverage": len(rows) / POPULATION,
            "split": "ABC→D",
            "replan_steps": values[0]["replan_steps"],
            "controller": values[0].get("controller", "relative"),
            "sequence_manifest_sha256": values[0]["sequence_manifest_sha256"],
            "source_sha256": values[0]["source_sha256"],
            "metric_units": {
                **{f"success_rate_{i}": "fraction" for i in range(1, 6)},
                "average_length": "tasks",
            },
        }
        artifacts = save_episode_results(
            context, rows, {"metrics": metrics, **metadata}
        )
        artifacts["traces"] = tuple(
            by_id[case.id].outputs["trace"]
            for case in cases
            if "trace" in by_id[case.id].outputs
        )
        return EvaluationResult(
            metrics=metrics, samples=tuple(rows), artifacts=artifacts, metadata=metadata
        )


class VidManCalvinFeedback(VidManCalvin):
    id = "vidman-calvin-feedback"
    name = "CALVIN ABC→D (measured-feedback controller)"
    protocol = ROBOT_CALVIN_FEEDBACK
    runtime = replace(
        VidManCalvin.runtime,
        imports=(*VidManCalvin.runtime.imports, "scipy.spatial.transform"),
    )
    options: ClassVar = {
        **VidManCalvin.options,
        "shard_size": Option(
            default=1, description="one fresh simulator per feedback chain"
        ),
    }

    def __init__(self, options=None):
        super().__init__({"shard_size": 1, **(options or {})})
        if self.shard_size != 1:
            raise ValueError("CALVIN feedback evaluation requires shard_size=1")

    def task_definitions(self):
        definitions = super().task_definitions()
        for definition in definitions.values():
            definition["controller"] = "feedback-v4"
        return definitions
