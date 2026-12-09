from __future__ import annotations

import tempfile
import unittest
from worldaakit import BenchmarkAdapter, ModelAdapter
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner


class TrackingModel(ModelAdapter):
    id = "tracking"
    version = "one"
    protocol = "test.private"
    inputs = {"question": "core.text"}
    outputs = {"answer": "core.text"}
    starts = 0
    closes = 0
    seen_inputs = ()

    def start(self, context):
        super().start(context)
        type(self).starts += 1

    def predict(self, request):
        type(self).seen_inputs = tuple(request.inputs)
        return {"answer": request.inputs["question"].data.upper()}

    def close(self):
        type(self).closes += 1
        super().close()


class PrivateBenchmark(BenchmarkAdapter):
    id = "private"
    version = "one"
    protocol = "test.private"
    inputs = {"question": "core.text"}
    outputs = {"answer": "core.text"}
    targets = {"answer": "core.text"}

    def cases(self, context):
        del context
        yield self.case(
            "one", inputs={"question": "secret?"}, targets={"answer": "SECRET?"}
        )

    def evaluate(self, cases, predictions, context):
        del context
        return {
            "accuracy": float(
                predictions[0].outputs["answer"].data == cases[0].targets["answer"].data
            )
        }


class IncompatibleBenchmark(PrivateBenchmark):
    id = "incompatible"
    protocol = "other.protocol"


class CommandModel(TrackingModel):
    id = "command-model"
    def predict(self, request):
        self.context.command(
            ["python", "-c", "print('tool-ready')"],
            runtime="core",
            name=f"tool-{request.case_id}",
        )
        return super().predict(request)


def registry() -> Registry:
    value = Registry()
    value.register_model(TrackingModel, source="test")
    value.register_model(CommandModel, source="test")
    value.register_benchmark(PrivateBenchmark, source="test")
    value.register_benchmark(IncompatibleBenchmark, source="test")
    return value


class RunnerTest(unittest.TestCase):
    def setUp(self):
        TrackingModel.starts = 0
        TrackingModel.closes = 0
        TrackingModel.seen_inputs = ()

    def test_plan_binds_by_protocol_and_named_ports(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="tracking",
                benchmark="private",
                output_dir=directory,
                registry=registry(),
            )
            decision = runner.plan()
            self.assertEqual(decision.status, "runnable")
            self.assertEqual(decision.binding.endpoint, "default")
            self.assertEqual(
                [stage.uses for stage in decision.plan.stages],
                ["benchmark.cases", "model.predict", "benchmark.evaluate"],
            )

    def test_run_prepares_only_needed_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="tracking",
                benchmark="private",
                output_dir=directory,
                registry=registry(),
            )
            self.assertTrue(runner.run()["success"])

    def test_end_to_end_keeps_targets_private_and_records_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="tracking",
                benchmark="private",
                output_dir=directory,
                registry=registry(),
            )
            self.assertTrue(runner.setup()["ready"])
            result = runner.run()
            self.assertTrue(result["success"])
            self.assertEqual(result["metrics"], {"accuracy": 1.0})
            self.assertEqual(TrackingModel.seen_inputs, ("question",))
            self.assertEqual(TrackingModel.starts, 1)
            self.assertEqual(TrackingModel.closes, 1)
            self.assertTrue((runner.run_dir / "artifacts" / "cases.jsonl").is_file())
            self.assertTrue(
                (runner.run_dir / "artifacts" / "predictions.jsonl").is_file()
            )
            self.assertTrue((runner.run_dir / "evidence" / "provenance.json").is_file())
            self.assertTrue((runner.run_dir / "scorecard.json").is_file())

    def test_resume_reuses_stage_results(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="tracking",
                benchmark="private",
                output_dir=directory,
                registry=registry(),
            )
            runner.setup()
            runner.run()
            result = runner.run()
            self.assertEqual(
                {item["status"] for item in result["stages"].values()}, {"cached"}
            )

    def test_incompatible_pair_is_not_applicable(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="tracking",
                benchmark="incompatible",
                output_dir=directory,
                registry=registry(),
            )
            self.assertEqual(runner.plan().status, "not_applicable")
            self.assertFalse(runner.setup()["ready"])

    def test_default_mock_is_a_real_runnable_example(self):
        with tempfile.TemporaryDirectory() as directory:
            discovered = Registry.discover(strict=True)
            runner = EvaluationRunner(
                model="mock",
                benchmark="mock",
                output_dir=directory,
                registry=discovered,
            )
            runner.setup()
            self.assertEqual(runner.run()["metrics"]["exact_match"], 1.0)

    def test_adapter_can_call_a_prepared_runtime_without_custom_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = EvaluationRunner(
                model="command-model",
                benchmark="private",
                output_dir=directory,
                registry=registry(),
            )
            self.assertTrue(runner.setup()["ready"])
            self.assertTrue(runner.run()["success"])
            self.assertTrue((runner.run_dir / "logs" / "tool-one.stdout.log").is_file())


if __name__ == "__main__":
    unittest.main()
