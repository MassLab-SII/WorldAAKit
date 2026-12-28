"""Public integration fixtures: no worker protocol, custom handler or registry table."""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from worldaakit import Artifact, ArtifactBundle, BenchmarkAdapter, ModelAdapter, Runtime
from worldaakit.options import Option


def event(context, kind, **values):
    with (Path(context.run_dir) / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"kind": kind, "pid": os.getpid(), **values}) + "\n")


ACTION = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}


class Stateful(ModelAdapter):
    id = "fixture-stateful"
    options = {"fail_case": Option(), "hang": Option(), "invalid": Option(), "local": Option()}
    endpoints = {"default": {"protocol": "test.interaction",
        "inputs": {"observation": "core.state", "task": "core.text"},
        "outputs": {"action": {"type": "core.action", "schema": ACTION}},
        "parameters": {"type": "object", "additionalProperties": False}, "stateful": True}}

    runtime = Runtime(environment=sys.executable, variables={"TEST_SIDE": "model"})

    def runtime_for_run(self):
        return None if self.options.get("local") else self.runtime

    def start(self, context):
        super().start(context)
        event(context, "load", side=os.environ.get("TEST_SIDE"))

    def reset(self, session_id):
        self.n, self.session_id = 0, session_id
        event(self.context, "reset", session=session_id)

    def sampling_state(self, restore=None):
        if restore is not None:
            self.n = restore["n"]
        return {"n": self.n, "pid": os.getpid()}

    def content_identity(self):
        return {"started_in": os.getpid()}

    def predict(self, request):
        self.n += 1
        event(self.context, "predict", n=self.n, turn=request.turn,
              session=self.session_id, parameters=request.parameters,
              inputs=list(request.inputs))
        if self.options.get("hang"):
            import time
            time.sleep(10)
        if request.case_id == self.options.get("fail_case"):
            raise ValueError("deliberate step failure")
        return {"action": [self.n] if self.options.get("invalid") else [self.n, 0]}

    def close(self):
        event(self.context, "close")
        super().close()


class SlowShutdown(Stateful):
    id = "fixture-slow-shutdown"
    options: ClassVar[dict] = {"shutdown_delay": Option()}

    def close(self):
        import time

        self.context.after_commit(lambda: time.sleep(self.options["shutdown_delay"]))
        super().close()


def game(case, context, options):
    """A gym-style loop written as a conversation; ``finally`` is the environment's close."""
    event(context, "environment", side=os.environ.get("TEST_SIDE"))
    n = 0
    try:
        while True:
            action = yield {"observation": Artifact("core.state", data=n), "task": case.inputs["task"]}
            n += 1
            event(context, "step", case=case.id)
            assert action.outputs["action"].data[0] == n, "episode state leaked"
            if options.get("terminate") == n:
                return None
    finally:
        event(context, "environment_close", case=case.id)
        if options.get("close_error"):
            raise ValueError("environment close failed")


class GameBenchmark(BenchmarkAdapter):
    id = "fixture-game"
    options = {"close_error": Option(), "count": Option(), "isolated": Option(), "terminate": Option()}
    protocol = "test.interaction"
    inputs = {"observation": "core.state", "task": "core.text"}
    outputs = {"action": {"type": "core.action", "schema": ACTION}}
    targets = {"secret": "core.text"}

    def runtime_for_run(self):
        if not self.options.get("isolated"):
            return None
        return Runtime(environment=sys.executable, variables={"TEST_SIDE": "environment"})

    def cases(self, context):
        for index in range(self.options.get("count", 4)):
            yield self.case(str(index), inputs={"task": "go"}, targets={"secret": "private"})

    def turns(self, case, context):
        return game(case, context, self.options)

    def evaluate(self, cases, predictions, context):
        return {"episodes": len(predictions), "truncated": sum(
            bundle.outputs["episode_trace"].metadata["truncated"] for bundle in predictions)}


class WorldResponse(GameBenchmark):
    id = "fixture-world-response"
    rollout_outputs = {"future": "core.state"}

    def rollout(self, case, model, context):
        # A benchmark-owned action sequence; no environment or policy-only assumption.
        state = 0
        for turn in range(3):
            result = model.invoke({"observation": Artifact("core.state", data=state), "task": case.inputs["task"]},
                                  turn=turn)
            state = result.outputs["action"].data[0]
        return ArtifactBundle(case.id, {"future": Artifact("core.state", data=state)})

    def evaluate(self, cases, predictions, context):
        return {"future": sum(bundle.outputs["future"].data for bundle in predictions)}


class FutureModel(ModelAdapter):
    id = "future-model"
    protocol = "test.world-dynamics"
    inputs = {"state": "core.state", "action": "core.action"}
    outputs = {"next_state": "core.state", "confidence": "core.number"}
    runtime = Runtime(environment=sys.executable)

    def predict(self, request):
        return {"next_state": request.inputs["state"].data + request.inputs["action"].data,
                "confidence": 1.0}


class FutureBenchmark(BenchmarkAdapter):
    id = "future-benchmark"
    protocol = FutureModel.protocol
    inputs, outputs = FutureModel.inputs, FutureModel.outputs
    rollout_outputs = {"future": "core.state"}

    def cases(self, context):
        yield self.case("world", inputs={"state": 0}, metadata={"actions": [1, 2, 3]})

    def rollout(self, case, model, context):
        state = case.inputs["state"]
        for turn, action in enumerate(case.metadata["actions"]):
            result = model.invoke({"state": state, "action": Artifact("core.action", data=action)}, turn=turn)
            state = result.outputs["next_state"]
        return ArtifactBundle(case.id, {"future": state})

    def evaluate(self, cases, predictions, context):
        return {"final_state": predictions[0].outputs["future"].data}


class CollectiveModel(Stateful):
    id = "collective-session"
    options = {"fail_rank": Option()}
    runtime = replace(Stateful.runtime, launcher="torchrun", gpus_per_replica=2)

    def start(self, context):
        import torch.distributed as dist
        super().start(context)
        dist.init_process_group("gloo", init_method="env://")

    def predict(self, request):
        import torch
        import torch.distributed as dist
        if self.options.get("fail_rank") == self.context.rank:
            raise ValueError("rank failed")
        result = super().predict(request)
        value = torch.tensor(self.context.rank + 1)
        dist.all_reduce(value)
        result["action"][1] = value.item()
        return result

    def close(self):
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
        super().close()
