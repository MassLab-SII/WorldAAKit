"""An official harness's own process calls the lane's model through the unified handle."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from worldaakit.adapter import ModelAdapter
from worldaakit.api.channel import connect
from worldaakit.contracts import Endpoint
from worldaakit.harness.benchmark import HarnessBenchmark
from worldaakit.interaction import BoundModel
from worldaakit._engine.planner import bind
from worldaakit._engine.sessions import ModelSession

SRC = Path(__file__).resolve().parents[2] / "src"
STATE = {"type": "core.state", "constraints": {"components": {"position": 3, "gripper": 1}}}
ACTION = {"type": "core.action", "constraints": {"space": "eef_pose", "reference": "delta", "chunk": 2},
          "schema": {"type": "array", "items": {"type": "array", "minItems": 4, "maxItems": 4,
                                                "items": {"type": "number"}}}}
PORTS = {"inputs": {"image": "core.image", "state": STATE, "prompt": "core.text"},
         "outputs": {"actions": ACTION}}


class Policy(ModelAdapter):
    id = "channel-policy-fixture"
    endpoints = {"policy": {"protocol": "control.policy", "stateful": True, **PORTS}}

    def reset(self, session_id):
        self.session, self.calls = session_id, 0

    def sampling_state(self, restore=None):
        if restore is not None:
            self.calls = restore["calls"]
        return {"calls": self.calls}

    def predict(self, request):
        if request.inputs["prompt"].data == "fail":
            raise RuntimeError("policy exploded")
        self.calls += 1
        image = np.asarray(Image.open(request.inputs["image"].uri))
        state = request.inputs["state"].data
        return {"actions": [[float(image.sum()), state["position"][0], self.calls, state["gripper"][0]]] * 2}


class Harness(HarnessBenchmark):
    id = "channel-harness-fixture"
    protocol = "control.policy"
    inputs = PORTS["inputs"]
    outputs = PORTS["outputs"]

    def task_definitions(self):
        return {"t-0": {"episodes": 1}}

    def materialize(self, context):
        return Path(context.work_dir)

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        result = Path(attempt_dir) / "result.json"
        subprocess.run([sys.executable, "-c", CLIENT, service["url"], str(result)], check=True,
                       env={**os.environ, "PYTHONPATH": str(SRC)}, timeout=60)
        (Path(attempt_dir) / "simulator_imports.json").write_text("{}")
        return result

    def validate_result(self, path, case):
        return json.loads(Path(path).read_text())

    def evaluate(self, cases, predictions, context):
        return {}


# The harness side: plain arrays, JSON and text by the benchmark's port names.
CLIENT = """
import json, sys
import numpy as np
from worldaakit.api.channel import connect
policy = connect(sys.argv[1])
frame = np.full((4, 5, 3), 2, dtype=np.uint8)[::-1]  # a non-contiguous view, as simulators return
answers = [policy.invoke({"image": frame, "state": {"position": np.array([0.5, 0, 0]), "gripper": [1.0]},
                          "prompt": "go"})["actions"] for _ in range(2)]
assert not list(policy.directory.iterdir()), "sent images are deleted once answered"
json.dump({"answers": answers, "endpoint": policy.endpoint["protocol"], "model": policy.provenance["model"]},
          open(sys.argv[2], "w"))
"""


def handle(tmp_path):
    benchmark = Harness()
    binding = bind(Policy.spec(), benchmark.spec())
    endpoint = Policy.spec().endpoint(binding.endpoint)
    context = SimpleNamespace(run_dir=tmp_path, work_dir=tmp_path, parameters={}, endpoint=endpoint)
    session = ModelSession(Policy(), context, endpoint=endpoint, binding=binding, benchmark=benchmark)
    case = next(benchmark.cases(None))
    session.reset(case.id)
    return benchmark, case, context, BoundModel(session, endpoint=endpoint, binding=binding,
                                                benchmark_spec=benchmark.spec(), case=case, parameters={})


def test_a_harness_task_calls_the_model_from_its_own_process(tmp_path):
    benchmark, case, context, model = handle(tmp_path)
    bundle = benchmark.rollout(case, model, context)
    result = json.loads(Path(bundle.provenance["native_source"]).read_text())
    assert result["answers"] == [[[120.0, 0.5, 1, 1.0]] * 2, [[120.0, 0.5, 2, 1.0]] * 2]
    assert result == {**result, "endpoint": "control.policy", "model": "channel-policy-fixture"}
    attempt = Path(bundle.provenance["attempt"])
    assert json.loads((attempt / "manifest.json").read_text())["service"]["url"].startswith("http://127.0.0.1:")
    assert json.loads((attempt / "service.json").read_text()) == {"ownership": "framework_channel"}
    # An in-process model has no import record of its own; a model session process would.
    assert not (attempt / "policy_imports.json").exists()


def test_the_model_error_explains_a_failed_harness(tmp_path):
    _, _, _, model = handle(tmp_path)
    with pytest.raises(RuntimeError, match="policy exploded"):
        with model.serve() as url:
            client = connect(url, directory=tmp_path / "sent")
            with pytest.raises(RuntimeError, match="model call invoke failed: RuntimeError: policy exploded"):
                client.invoke({"image": np.zeros((2, 2, 3), np.uint8), "state": {"position": [0, 0, 0],
                               "gripper": [0]}, "prompt": "fail"})
            raise subprocess.CalledProcessError(1, "harness")
    assert not list((tmp_path / "sent").iterdir())


def test_a_harness_snapshots_and_restores_the_sampling_state(tmp_path):
    _, _, _, model = handle(tmp_path)
    frame = {"image": np.zeros((2, 2, 3), np.uint8), "state": {"position": [0, 0, 0], "gripper": [0]},
             "prompt": "go"}
    with model.serve() as url:
        client = connect(url)
        client.invoke(frame)
        saved = client.sampling_state()
        client.invoke(frame)
        assert client.sampling_state(saved) == saved == {"calls": 1}
        assert client.invoke(frame)["actions"][0][2] == 2  # the stream continues from the snapshot


def test_inputs_are_validated_by_the_benchmark_ports(tmp_path):
    _, _, _, model = handle(tmp_path)
    with model.serve() as url:
        client = connect(url)
        assert client.info["inputs"] == {"image": "core.image", "state": "core.state", "prompt": "core.text"}
        with pytest.raises(RuntimeError, match="undeclared ports: speed"):
            client.invoke({"speed": 1})


def test_a_lane_pins_its_model_session_to_the_lane_device():
    benchmark = Harness({"gpus": "2,3"})
    assert benchmark.options["lanes"] == [{"gpu": "2", "model": {"gpus": "2"}},
                                          {"gpu": "3", "model": {"gpus": "3"}}]


def test_semantic_constraints_survive_the_endpoint_round_trip():
    endpoint = Policy.spec().endpoint("policy")
    restored = Endpoint.from_value(endpoint.to_dict(), id="policy")
    assert restored.outputs["actions"].constraints == ACTION["constraints"]
