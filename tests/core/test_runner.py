from __future__ import annotations

import pytest

from worldaakit import BenchmarkAdapter, ModelAdapter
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


class BooleanMetricBenchmark(PrivateBenchmark):
    id = "boolean-metric"

    def evaluate(self, cases, predictions, context):
        del cases, predictions, context
        return {"accuracy": True}


class CommandModel(TrackingModel):
    id = "command-model"

    def predict(self, request):
        self.context.command(
            ["python", "-c", "print('tool-ready')"],
            runtime="core",
            name=f"tool-{request.case_id}",
        )
        return super().predict(request)


@pytest.fixture
def make_runner(tmp_path, isolated_registry):
    TrackingModel.starts = TrackingModel.closes = 0
    TrackingModel.seen_inputs = ()
    isolated_registry.register_model(TrackingModel, source="test")
    isolated_registry.register_model(CommandModel, source="test")
    isolated_registry.register_benchmark(PrivateBenchmark, source="test")
    isolated_registry.register_benchmark(IncompatibleBenchmark, source="test")
    isolated_registry.register_benchmark(BooleanMetricBenchmark, source="test")

    def create(*, model="tracking", benchmark="private"):
        return EvaluationRunner(model=model, benchmark=benchmark, output_dir=tmp_path, registry=isolated_registry)

    return create


def test_plan_binds_by_protocol_and_named_ports(make_runner):
    decision = make_runner().plan()
    assert decision.status == "runnable"
    assert decision.binding.endpoint == "default"
    assert [stage.uses for stage in decision.plan.stages] == [
        "benchmark.cases", "model.predict", "benchmark.evaluate",
    ]


def test_run_prepares_only_needed_requirements(make_runner):
    assert make_runner().run()["success"]


def test_end_to_end_keeps_targets_private_and_records_evidence(make_runner):
    runner = make_runner()
    assert runner.setup()["ready"]
    result = runner.run()
    assert result["success"]
    assert result["metrics"] == {"accuracy": 1.0}
    assert TrackingModel.seen_inputs == ("question",)
    assert TrackingModel.starts == TrackingModel.closes == 1
    for path in ("artifacts/cases.jsonl", "artifacts/predictions.jsonl", "evidence/provenance.json", "scorecard.json"):
        assert (runner.run_dir / path).is_file()


def test_evaluation_rejects_boolean_metrics_instead_of_counting_them_as_one(
    make_runner,
):
    result = make_runner(benchmark="boolean-metric").run()

    assert not result["success"]
    assert (
        "metric names must be non-empty and values numeric"
        in result["stages"]["evaluate"]["error"]
    )


def test_resume_reuses_stage_results(make_runner):
    runner = make_runner()
    runner.setup()
    runner.run()
    result = runner.run()
    assert {item["status"] for item in result["stages"].values()} == {"cached"}


def test_incompatible_pair_is_not_applicable(make_runner):
    runner = make_runner(benchmark="incompatible")
    assert runner.plan().status == "not_applicable"
    assert not runner.setup()["ready"]


def test_default_mock_is_a_real_runnable_example(tmp_path, registry):
    runner = EvaluationRunner(model="mock", benchmark="mock", output_dir=tmp_path, registry=registry)
    runner.setup()
    assert runner.run()["metrics"]["exact_match"] == 1.0


def test_adapter_can_call_a_prepared_runtime_without_custom_stages(make_runner):
    runner = make_runner(model="command-model")
    assert runner.setup()["ready"]
    assert runner.run()["success"]
    assert (runner.run_dir / "logs/tool-one.stdout.log").is_file()
