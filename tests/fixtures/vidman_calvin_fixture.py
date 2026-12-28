"""CPU-only environment/policies for adapter integration; no physical scores."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np

from worldaakit import ModelAdapter
from worldaakit.api.channel import connect
from worldaakit.benchmarks._backends.vidman_calvin import (
    CALVIN,
    CHAIN_LENGTH,
    MANIFEST_SHA256,
    POPULATION,
    SCHEMA,
    SOURCE_SHA256,
    VIDMAN,
    sequence_manifest,
)
from worldaakit.benchmarks._backends.vidman_calvin.native import evaluate_shard
from worldaakit.benchmarks._backends.vidman_calvin.trace import Trace
from worldaakit.benchmarks.vidman_calvin import VidManCalvin
from worldaakit.io import write_json
from worldaakit.options import Option
from worldaakit.runtime import Runtime


class Environment:
    def __init__(self):
        self.closed = False
        self.resets = []
        self.actions = []
        self.solved = False

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        self.solved = False
        return self.get_obs()

    def get_obs(self):
        return {
            "rgb_obs": {
                "rgb_static": np.full((6, 8, 3), 7, np.uint8),
                "rgb_gripper": np.full((4, 4, 3), 9, np.uint8),
            },
            "robot_obs": np.arange(15, dtype=np.float32),
        }

    def get_info(self):
        return {"solved": self.solved, "steps": len(self.actions)}

    def step(self, action):
        self.actions.append(np.array(action).copy())
        self.solved = bool(action[0] > 0)
        return self.get_obs(), 0.0, False, self.get_info()

    def close(self):
        self.closed = True


class Oracle:
    def get_task_info_for_set(self, start, current, tasks):
        return tasks if current["solved"] else set()


def initial_state(condition):
    return np.arange(15), np.arange(24)


def reference_loop(
    env, model, checker, initial, chain, annotations, debug, directory, index, max_steps
):
    """Small fixture only; a separate opt-in test executes the actual pinned loop."""
    robot, scene = initial_state(initial)
    env.reset(robot_obs=robot, scene_obs=scene)
    completed = 0
    for task in chain:
        model.reset()
        start = env.get_info()
        for _ in range(max_steps):
            actions = model.step(env.get_obs(), annotations[task][0])
            _, _, _, current = env.step(actions[0])
            if checker.get_task_info_for_set(start, current, {task}):
                completed += 1
                break
        else:
            break
    return completed


class Policy(ModelAdapter):
    id = "calvin-policy-fixture"
    version = "fixture-1"
    endpoints: ClassVar = {
        "policy": {
            "protocol": VidManCalvin.protocol,
            "stateful": True,
            "inputs": {
                key: value
                for key, value in VidManCalvin.inputs.items()
                if key != "scenario"
            },
            "outputs": VidManCalvin.outputs,
        }
    }
    options: ClassVar = {"completed": Option()}

    def reset(self, session_id):
        self.succeed = False
        if session_id.startswith("calvin/"):
            self.succeed = int(session_id.rsplit("/", 1)[1]) < self.options.get(
                "completed", 2
            )

    def predict(self, request):
        from PIL import Image

        assert np.asarray(Image.open(request.inputs["image"].uri)).shape == (6, 8, 3)
        assert np.asarray(Image.open(request.inputs["wrist_image"].uri)).shape == (
            4,
            4,
            3,
        )
        assert request.inputs["robot_obs"].data == list(range(15))
        return {"action": [float(self.succeed), 0, 0, 0, 0, 0, 0]}


def run_fixture(payload, context):
    manifest = sequence_manifest()
    sequences = [(dict(item["initial_condition"]), item["tasks"]) for item in manifest]
    annotations = {
        task: [task + " first", task + " unused second"]
        for item in manifest
        for task in item["tasks"]
    }
    env = Environment()
    with Trace(payload["trace"]) as trace, connect(payload["policy"]) as channel:
        rows = evaluate_shard(
            env,
            channel,
            Oracle(),
            annotations,
            sequences,
            payload["definition"],
            reference_loop,
            context,
            payload["case_id"],
            trace=trace,
        )
        result = {
            "schema_version": SCHEMA,
            "vidman_revision": VIDMAN["revision"],
            "calvin_revision": CALVIN["revision"],
            "population": POPULATION,
            "chain_length": CHAIN_LENGTH,
            "replan_steps": 1,
            **{
                key: payload["definition"][key]
                for key in ("first", "last", "max_steps")
            },
            "sequence_manifest_sha256": MANIFEST_SHA256,
            "source_sha256": SOURCE_SHA256,
            "policy": channel.model,
            "episode_records": rows,
        }
    assert env.closed
    write_json(Path(payload["output"]), result)
    return str(payload["output"])


class Benchmark(VidManCalvin):
    id = "calvin-benchmark-fixture"
    runtime = Runtime()

    def materialize(self, context):
        return context.work_dir

    def execute_task(
        self, case, service, workspace, attempt_dir, context, timeout_seconds
    ):
        output = attempt_dir / "result.json"
        context.call(
            run_fixture,
            {
                "definition": dict(case.metadata),
                "case_id": case.id,
                "policy": service["url"],
                "output": str(output),
                "trace": str(attempt_dir / "trace.zip"),
            },
            with_context=True,
            runtime="core",
            native_record=attempt_dir / "simulator_imports.json",
            name="calvin-fixture-" + case.id,
            timeout_seconds=timeout_seconds,
        )
        return output


class Channel:
    def __init__(self):
        self.resets, self.inputs = [], []

    def reset(self, session):
        self.resets.append(session)
        self.subtask = int(session.rsplit("/", 1)[1])

    def invoke(self, inputs, *, turn):
        self.inputs.append((copy.deepcopy(inputs), turn))
        return {"action": [float(self.subtask < 2), 0, 0, 0, 0, 0, 0]}


def exercise_loop(tmp_path, loop):
    context = SimpleNamespace(report_progress=lambda *args, **kwargs: None)
    manifest = sequence_manifest()
    sequences = [(dict(item["initial_condition"]), item["tasks"]) for item in manifest]
    annotations = {
        task: [task + " first", task + " second"]
        for item in manifest
        for task in item["tasks"]
    }
    env, channel = Environment(), Channel()
    definition = {"first": 0, "last": 1, "max_steps": 2}
    with Trace(tmp_path / "trace.zip") as trace:
        rows = evaluate_shard(
            env,
            channel,
            Oracle(),
            annotations,
            sequences,
            definition,
            loop,
            context,
            "shard",
            trace=trace,
        )
        assert env.closed
        assert rows[0]["completed"] == 2
        assert [task["steps"] for task in rows[0]["subtasks"]] == [1, 1, 2]
        assert len(env.resets) == 1
        assert len(channel.resets) == 3
        assert len(env.actions) == 4
        assert [turn for _, turn in channel.inputs] == list(range(4))
        assert all(inputs["prompt"].endswith(" first") for inputs, _ in channel.inputs)
        assert all(
            action[-1] == -1 for action in env.actions
        )  # zero is closed, not open
        assert all(inputs["image"].shape == (6, 8, 3) for inputs, _ in channel.inputs)
        events = [
            json.loads(line)
            for line in (tmp_path / "events.jsonl").read_text().splitlines()
        ]
        assert sum(event["kind"] == "simulator.step.completed" for event in events) == 4
        assert sum(event["kind"] == "calvin.oracle.result" for event in events) == 4
        assert events[-1]["kind"] == "simulator.close.completed"
        assert rows[0]["sequence"] == manifest[0]["tasks"]


def result(counts=(2, 5, 0), max_steps=2, first=0):
    manifest = sequence_manifest()
    rows = []
    for index, count in enumerate(counts, first):
        tasks = manifest[index]["tasks"]
        subtasks = [
            {
                "task": tasks[i],
                "steps": 1 if i < count else max_steps,
                "success": i < count,
            }
            for i in range(min(count + 1, 5))
        ]
        rows.append(
            {
                "episode_id": f"calvin/{index:04d}",
                "sequence_index": index,
                "sequence": tasks,
                "initial_condition": manifest[index]["initial_condition"],
                "completed": count,
                "subtasks": subtasks,
                "steps": sum(s["steps"] for s in subtasks),
            }
        )
    return {
        "schema_version": SCHEMA,
        "vidman_revision": VIDMAN["revision"],
        "calvin_revision": CALVIN["revision"],
        "population": POPULATION,
        "chain_length": CHAIN_LENGTH,
        "replan_steps": 1,
        "first": first,
        "last": first + len(counts),
        "max_steps": max_steps,
        "sequence_manifest_sha256": MANIFEST_SHA256,
        "source_sha256": dict(SOURCE_SHA256),
        "policy": {"id": "fixture-policy", "version": "1"},
        "episode_records": rows,
    }
