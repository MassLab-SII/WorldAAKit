from __future__ import annotations

import tempfile
import unittest

from worldaakit import (
    Artifact,
    ArtifactBundle,
    AsyncModelAdapter,
    BenchmarkAdapter,
    ModelAdapter,
    Operation,
)
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


class AsyncAssetsModel(AsyncModelAdapter):
    id = "async-assets"
    version = "one"
    endpoints = {
        "generate": {
            "protocol": "world.assets",
            "inputs": {"prompt": "core.text", "images": "core.image[]?"},
            "outputs": {
                "video": "core.video",
                "depth": "core.depth",
                "mesh": "core.mesh",
                "splat": "core.splat",
            },
        }
    }
    submits = 0
    complete = False

    def submit(self, request):
        type(self).submits += 1
        return Operation(
            "operation-1",
            metadata={"case_id": request.case_id, "request_id": request.id},
        )

    def poll(self, operation):
        return Operation(
            operation.id,
            state="completed" if type(self).complete else "running",
            metadata=operation.metadata,
        )

    def collect(self, operation):
        return ArtifactBundle(
            case_id=str(operation.metadata["case_id"]),
            request_id=str(operation.metadata["request_id"]),
            outputs={
                "video": Artifact("core.video", uri="https://example.test/video.mp4"),
                "depth": Artifact("core.depth", uri="https://example.test/depth.exr"),
                "mesh": Artifact("core.mesh", uri="https://example.test/mesh.glb"),
                "splat": Artifact("core.splat", uri="https://example.test/world.ply"),
            },
        )


class AssetsBenchmark(BenchmarkAdapter):
    id = "assets"
    version = "one"
    protocol = "world.assets"
    inputs = {"prompt": "core.text", "images": "core.image[]?"}
    outputs = {
        "video": "core.video",
        "depth": "core.depth",
        "mesh": "core.mesh",
        "splat": "core.splat",
    }

    def cases(self, context):
        del context
        yield self.case("scene", inputs={"prompt": "a room"})

    def evaluate(self, cases, predictions, context):
        del cases, context
        return {"asset_count": float(len(predictions[0].outputs))}


class PolicyModel(ModelAdapter):
    id = "policy"
    version = "one"
    protocol = "control.step"
    inputs = {"observation": "core.state"}
    outputs = {"action": "core.action"}

    def predict(self, request):
        return {"action": int(request.inputs["observation"].data) + 1}


class ClosedLoopBenchmark(BenchmarkAdapter):
    id = "closed-loop"
    version = "one"
    protocol = "control.step"
    inputs = {"observation": "core.state"}
    outputs = {"action": "core.action"}

    def cases(self, context):
        del context
        yield self.case("episode", inputs={"observation": 0}, parameters={"horizon": 5})

    def evaluate(self, cases, predictions, context):
        del cases, context
        return {"steps": float(len(predictions[0].outputs["episode_trace"].data))}

    def turns(self, case, context):
        state = int(case.inputs["observation"].data)
        while state < 2:
            action = yield {"observation": Artifact("core.state", data=state)}
            state = int(action.outputs["action"].data)


def make_registry(*classes):
    registry = Registry()
    for value in classes:
        if issubclass(value, ModelAdapter):
            registry.register_model(value, source="test")
        else:
            registry.register_benchmark(value, source="test")
    return registry


class ProtocolTest(unittest.TestCase):
    def test_async_multi_asset_job_resumes_without_resubmission(self):
        AsyncAssetsModel.submits = 0
        AsyncAssetsModel.complete = False
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="async-assets",
                benchmark="assets",
                output_dir=directory,
                registry=make_registry(AsyncAssetsModel, AssetsBenchmark),
                model_options={"max_polls": 1},
            )
            runner.setup()
            first = runner.run()
            self.assertFalse(first["success"])
            self.assertEqual(AsyncAssetsModel.submits, 1)
            AsyncAssetsModel.complete = True
            second = runner.run()
            self.assertTrue(second["success"])
            self.assertEqual(second["metrics"], {"asset_count": 4.0})
            self.assertEqual(AsyncAssetsModel.submits, 1)

    def test_closed_loop_uses_shared_episode_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="policy",
                benchmark="closed-loop",
                output_dir=directory,
                registry=make_registry(PolicyModel, ClosedLoopBenchmark),
            )
            runner.setup()
            result = runner.run()
            self.assertTrue(result["success"])
            self.assertEqual(result["metrics"], {"steps": 2.0})

if __name__ == "__main__":
    unittest.main()
