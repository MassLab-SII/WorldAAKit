from __future__ import annotations

import unittest
from pathlib import Path

from worldaakit import Artifact, Case, ModelAdapter, Port, Request
from worldaakit.contracts import EvaluationResult, Input, Plan, Stage
from worldaakit.contracts import artifact_value_from_dict, artifact_value_to_dict


class Echo(ModelAdapter):
    id = "test.echo"
    version = "abc123"
    protocol = "test.echo"
    inputs = {"prompt": "core.text", "images": "core.image[]?"}
    outputs = {"answer": "core.text"}

    def predict(self, request):
        return {"answer": request.inputs["prompt"].data}


class ContractsTest(unittest.TestCase):
    def test_execution_timeouts_are_finite_positive_values(self):
        from worldaakit.contracts import ExecutionSpec

        for timeout in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                ExecutionSpec(timeout_seconds=timeout)

    def test_numeric_actions_and_declared_metadata_are_validated(self):
        port = Port("core.action", schema={"type": "array", "items": {"type": "number"}},
                    constraints={"units": "radians", "max_hz": 30, "formats": ["joints", "cartesian"]})
        port.validate(Artifact("core.action", data=[0], metadata={"max_hz": 20, "formats": "joints"}), name="action")
        for artifact in (Artifact("core.action", data=[float("nan")]),
                         Artifact("core.action", data=[0], metadata={"units": "degrees"}),
                         Artifact("core.action", data=[0], metadata={"max_hz": 60})):
            with self.subTest(artifact=artifact), self.assertRaises(ValueError):
                port.validate(artifact, name="action")

    def test_artifact_requires_one_payload_and_round_trips_bytes(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            Artifact("core.bytes")
        artifact = Artifact("custom.bytes", data=b"abc")
        restored = artifact_value_from_dict(artifact_value_to_dict(artifact))
        self.assertEqual(restored.data, b"abc")

    def test_file_helper_keeps_the_reference_explicit(self):
        artifact = Artifact.file("core.video", Path("video.mp4"), split="test")
        self.assertEqual(artifact.uri, "video.mp4")
        self.assertEqual(artifact.metadata["split"], "test")

    def test_concise_ports_support_many_optional_and_json_schema(self):
        endpoint = Echo.spec().endpoint("default")
        self.assertTrue(endpoint.inputs["images"].many)
        self.assertFalse(endpoint.inputs["images"].required)
        port = Port(
            "custom.point",
            schema={
                "type": "object",
                "required": ["x"],
                "properties": {"x": {"type": "number"}},
            },
        )
        with self.assertRaisesRegex(ValueError, "required property"):
            port.validate(Artifact("custom.point", data={}), name="point")

    def test_case_keeps_targets_outside_model_inputs(self):
        case = Case(
            "one",
            inputs={"prompt": Artifact("core.text", data="hello")},
            targets={"answer": Artifact("core.text", data="secret")},
        )
        request = Request(
            case_id=case.id,
            endpoint="default",
            inputs=case.inputs,
            outputs=("answer",),
        )
        self.assertNotIn("answer", request.inputs)

    def test_simple_model_adapter_builds_and_validates_its_contract(self):
        model = Echo()
        request = Request(
            case_id="one",
            endpoint="default",
            inputs={"prompt": Artifact("core.text", data="hello")},
            outputs=("answer",),
        )
        result = model.invoke(request)
        self.assertEqual(result.outputs["answer"].data, "hello")

    def test_plan_checks_types_and_cycles(self):
        producer = Stage("a", "produce", outputs={"value": "core.text"})
        consumer = Stage(
            "b",
            "consume",
            inputs={
                "value": Input("a", "value", port=Port("core.video", semantic="value"))
            },
            outputs={"result": "core.metrics"},
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Plan("bad", (producer, consumer))
        with self.assertRaisesRegex(ValueError, "cycle"):
            Plan(
                "cycle",
                (
                    Stage("a", "noop", needs=("b",)),
                    Stage("b", "noop", needs=("a",)),
                ),
            )

    def test_evaluation_result_from_value_rejects_boolean_metrics(self):
        for payload in (
            {"accuracy": True},
            {"metrics": {"accuracy": False}},
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(
                ValueError, "metric names must be non-empty and values numeric"
            ):
                EvaluationResult.from_value(payload)
        self.assertEqual(
            EvaluationResult.from_value({"accuracy": 1}).metrics, {"accuracy": 1.0}
        )
        self.assertEqual(
            EvaluationResult.from_value({"metrics": {"accuracy": 0}}).metrics,
            {"accuracy": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
