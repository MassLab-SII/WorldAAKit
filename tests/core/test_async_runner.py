"""Ordinary runner integration: durable API receipts, cohorts and suite budgets."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from worldaakit.adapter import AsyncModelAdapter, BenchmarkAdapter, Deferred, Excluded
from worldaakit.options import Option
from worldaakit.api.driver import GenerationRejected
from worldaakit.contracts import Artifact, ArtifactBundle, Operation
from worldaakit.io import read_json, read_jsonl, write_json
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit._engine.runtime import RuntimeCancelled
from worldaakit.suite import SuiteRunner, load_suite


class FakeProvider(AsyncModelAdapter):
    id = "fake-async-provider"
    version = "1"
    protocol = "test.async-media"
    inputs = {"prompt": "core.text"}
    outputs = {"media": "core.binary"}
    submissions = []
    polls = []
    collections = []
    fail_poll = set()
    cancel_poll = set()
    rejections = {}

    @classmethod
    def classify(cls, error, *, options=None):
        if isinstance(error, GenerationRejected) and error.code == "content_filter":
            return Excluded(error.code, str(error))
        if isinstance(error, OSError):
            return Deferred(str(error))
        return super().classify(error, options=options)

    def submit(self, request):
        type(self).submissions.append(request.case_id)
        if code := self.rejections.get(request.case_id):
            raise GenerationRejected("Provider refused this sample", code=code)
        return Operation(
            f"accepted-{len(self.submissions)}", metadata={"request": request.to_dict()}
        )

    def poll(self, operation):
        case_id = operation.metadata["request"]["case_id"]
        type(self).polls.append((case_id, operation.id))
        if case_id in self.cancel_poll:
            raise RuntimeCancelled("cancelled while waiting for accepted task")
        if case_id in self.fail_poll:
            raise OSError("Temporary provider polling failure")
        return replace(operation, state="succeeded")

    def collect(self, operation):
        request = operation.metadata["request"]
        type(self).collections.append((request["case_id"], operation.id))
        output = self.context.run_dir / "provider-output" / f"{request['id']}.bin"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(f"generated:{request['case_id']}".encode())
        return ArtifactBundle(
            case_id=request["case_id"], request_id=request["id"],
            outputs={"media": Artifact.file("core.binary", output)},
        )


class MediaBenchmark(BenchmarkAdapter):
    id = "async-media-benchmark"
    version = "1"
    protocol = FakeProvider.protocol
    inputs = FakeProvider.inputs
    outputs = FakeProvider.outputs
    options = {"names": Option()}
    evaluations = []

    def cases(self, context):
        for name in self.options.get("names", ("a", "b", "c")):
            yield self.case(name, inputs={"prompt": name}, metadata={"group": name.split("/")[0]})

    def evaluate(self, cases, predictions, context):
        MediaBenchmark.evaluations.append(tuple(case.id for case in cases))
        for case, prediction in zip(cases, predictions, strict=True):
            assert case.id == prediction.case_id
            assert Path(prediction.outputs["media"].uri).read_bytes() == f"generated:{case.id}".encode()
        return {"scored": float(len(cases))}


class OtherBenchmark(MediaBenchmark):
    id = "other-async-media-benchmark"


class GroupBenchmark(MediaBenchmark):
    id = "group-async-media-benchmark"

    @classmethod
    def scoring_exclusions(cls, cases, unavailable):
        incomplete = {case.metadata["group"] for case in cases if case.id in unavailable}
        return {
            case.id: "The complete scoring group is required"
            for case in cases if case.id not in unavailable and case.metadata["group"] in incomplete
        }


@pytest.fixture
def registry():
    FakeProvider.submissions, FakeProvider.polls, FakeProvider.collections = [], [], []
    FakeProvider.fail_poll, FakeProvider.cancel_poll, FakeProvider.rejections = set(), set(), {}
    MediaBenchmark.evaluations = []
    registry = Registry()
    registry.register_model(FakeProvider, source="fixture")
    for benchmark in (MediaBenchmark, OtherBenchmark, GroupBenchmark):
        registry.register_benchmark(benchmark, source="fixture")
    return registry


def options(**overrides):
    return {"concurrency": 1, "submit_interval_seconds": 0, **overrides}


def runner(root, registry, *, names=("a", "b", "c"), benchmark=MediaBenchmark, **model_options):
    return EvaluationRunner(
        model=FakeProvider.id, benchmark=benchmark.id, registry=registry, output_dir=root,
        model_options=options(**model_options), benchmark_options={"names": list(names)},
    )


def receipts(root):
    # Reused receipts live in the output root's state; --no-cache keeps them in its run.
    return [read_json(path) for pattern in (".state/operations/*/*.json", ".operations/*/*.json")
            for path in root.glob(pattern)]


def receipt(root, case_id):
    matches = [row for row in receipts(root) if row["case_id"] == case_id]
    assert len(matches) == 1
    return matches[0]


def coverage(run):
    return read_json(run.run_dir / "result.json")["metadata"]["generation_coverage"]


def suite(root, registry, *, first, second, maximum):
    config = root / "suite.json"
    write_json(config, {
        "name": "async-budget", "output_dir": str(root / "results"),
        "runs": [
            {"model": FakeProvider.id, "benchmark": benchmark.id,
             "model_options": options(max_new_tasks=maximum), "benchmark_options": {"names": names}}
            for benchmark, names in ((MediaBenchmark, first), (OtherBenchmark, second))
        ],
    })
    return SuiteRunner(load_suite(config), registry)


def test_deferred_error_drains_queue_blocks_scoring_and_resumes_original_operation(tmp_path, registry):
    FakeProvider.fail_poll = {"b"}
    first = runner(tmp_path, registry)
    report = first.run()
    assert not report["success"]
    assert FakeProvider.submissions == ["a", "b", "c"]
    assert [case for case, _ in FakeProvider.collections] == ["a", "c"]
    assert not MediaBenchmark.evaluations
    assert not (first.run_dir / "result.json").exists()
    accepted = receipt(tmp_path, "b")["operation"]["id"]

    FakeProvider.fail_poll.clear()
    second = runner(tmp_path, registry, max_new_tasks=0, concurrency=2,
                    retry_failed_samples=True, skip_timeouts=True,
                    request_timeout_seconds=30, poll_timeout_seconds=120,
                    retry_interval_seconds=1, max_retries=2)
    assert second.run()["success"]
    assert FakeProvider.submissions == ["a", "b", "c"]
    assert Counter(case for case, _ in FakeProvider.collections) == {"a": 1, "b": 1, "c": 1}
    assert [operation for case, operation in FakeProvider.polls if case == "b"] == [accepted, accepted]
    assert coverage(second)["generation_coverage"] == 1.0


def test_custom_request_validation_finishes_before_any_submission(tmp_path, registry, monkeypatch):
    checked = []

    def validate(self, request):
        checked.append(request.case_id)
        if request.case_id == "b":
            raise ValueError("unsupported provider input")

    monkeypatch.setattr(FakeProvider, "validate_generation_request", validate)
    report = runner(tmp_path, registry).run()
    assert not report["success"]
    assert checked == ["a", "b"]
    assert not FakeProvider.submissions
    assert not receipts(tmp_path)
    assert not MediaBenchmark.evaluations


def test_legacy_paid_results_and_inflight_receipts_survive_adapter_rename(tmp_path, registry, monkeypatch):
    import shutil

    FakeProvider.fail_poll = {"b"}
    assert not runner(tmp_path, registry).run()["success"]
    shutil.rmtree(tmp_path / ".state/samples")
    monkeypatch.setattr(FakeProvider, "version", "renamed-adapter")
    FakeProvider.fail_poll.clear()
    assert runner(tmp_path, registry, max_new_tasks=0).run()["success"]
    assert FakeProvider.submissions == ["a", "b", "c"]
    assert sorted(case for case, _ in FakeProvider.collections) == ["a", "b", "c"]
    assert MediaBenchmark.evaluations == [("a", "b", "c")]


def test_known_rejection_is_persistent_and_scoring_reports_the_reduced_cohort(tmp_path, registry):
    FakeProvider.rejections = {"b": "content_filter"}
    first = runner(tmp_path, registry)
    report = first.run()
    assert report["success"]
    assert report["predictions"] == 2
    assert MediaBenchmark.evaluations == [("a", "c")]
    cohort = coverage(first)
    assert (cohort["selected_cases"], cohort["scored_cases"], cohort["rejected_cases"]) == (3, 2, 1)
    assert cohort["generation_coverage"] == pytest.approx(2 / 3)
    assert cohort["full_sample_coverage"] is False
    assert cohort["excluded_samples"][0]["case_id"] == "b"

    # Force sample-level recovery instead of satisfying this check from a cached stage.
    (first.run_dir / "evidence/stages/predict.json").unlink()
    second = runner(tmp_path, registry, max_new_tasks=0)
    report = second.run()
    assert report["success"]
    assert report["stages"]["predict"]["status"] == "completed"
    assert FakeProvider.submissions == ["a", "b", "c"]
    assert coverage(second)["rejected_cases"] == 1


def test_no_cache_regenerates_successes_but_keeps_permanent_refusals(tmp_path, registry):
    FakeProvider.rejections = {"b": "content_filter"}
    first = runner(tmp_path, registry, max_new_tasks=3)
    assert first.run()["success"]
    accepted = receipt(tmp_path, "a")["operation"]["id"]

    second = runner(tmp_path, registry, max_new_tasks=3)
    second.reuse_results = False
    assert second.run()["success"]
    assert FakeProvider.submissions == ["a", "b", "c", "a", "c"]
    replacement = receipt(second.run_dir, "a")["operation"]["id"]
    assert replacement != accepted
    assert [operation for case, operation in FakeProvider.collections if case == "a"] == [accepted, replacement]
    assert {row["case_id"] for row in receipts(second.run_dir)} == {"a", "c"}
    assert receipt(tmp_path, "a")["operation"]["id"] == accepted
    assert coverage(second)["rejected_cases"] == 1

    third = runner(tmp_path, registry, max_new_tasks=0)
    third.reuse_results = False
    report = third.run()
    assert not report["success"]
    assert report["metrics"] == {}
    assert FakeProvider.submissions == ["a", "b", "c", "a", "c"]


def test_unknown_provider_refusal_does_not_authorize_scoring_or_resubmission(tmp_path, registry):
    FakeProvider.rejections = {"b": "unknown_refusal"}
    for _ in range(2):
        run = runner(tmp_path, registry)
        report = run.run()
        assert not report["success"]
        assert report["metrics"] == {}
        assert not (run.run_dir / "result.json").exists()
    assert not MediaBenchmark.evaluations
    assert FakeProvider.submissions == ["a", "b", "c"]
    assert receipt(tmp_path, "b")["rejection"]["code"] == "unknown_refusal"


def test_suite_shares_new_submission_budget_across_benchmarks(tmp_path, registry):
    run = suite(tmp_path, registry, first=["a", "b"], second=["c", "d"], maximum=2)
    first = run.run()
    assert not first["success"]
    assert [cell["success"] for cell in first["cells"]] == [True, False]
    assert FakeProvider.submissions == ["a", "b"]

    second = run.run()
    assert second["success"]
    assert FakeProvider.submissions == ["a", "b", "c", "d"]
    assert [cell["metrics"] for cell in second["cells"]] == [{"scored": 2.0}, {"scored": 2.0}]


def test_exhausted_suite_budget_still_recovers_an_accepted_task_in_later_benchmark(tmp_path, registry):
    FakeProvider.fail_poll = {"accepted"}
    initial = runner(tmp_path / "results", registry, names=("accepted",),
                     benchmark=OtherBenchmark, max_new_tasks=1)
    assert not initial.run()["success"]
    accepted = receipt(tmp_path / "results", "accepted")["operation"]["id"]
    FakeProvider.fail_poll.clear()

    run = suite(tmp_path, registry, first=["new"], second=["accepted"], maximum=1)
    report = run.run()
    assert report["success"]
    assert FakeProvider.submissions == ["accepted", "new"]
    assert ("accepted", accepted) in FakeProvider.collections
    assert [cell["metrics"] for cell in report["cells"]] == [{"scored": 1.0}, {"scored": 1.0}]


def test_cancelled_run_recovers_the_accepted_task_without_a_new_post(tmp_path, registry):
    FakeProvider.cancel_poll = {"a"}
    first = runner(tmp_path, registry, names=("a",))
    report = first.run()
    assert not report["success"]
    assert report["stages"]["predict"]["status"] == "cancelled"
    assert not MediaBenchmark.evaluations
    accepted = receipt(tmp_path, "a")["operation"]["id"]

    FakeProvider.cancel_poll.clear()
    second = runner(tmp_path, registry, names=("a",), max_new_tasks=0)
    assert second.run()["success"]
    assert FakeProvider.submissions == ["a"]
    assert FakeProvider.collections == [("a", accepted)]


def test_damaged_completed_media_is_collected_from_the_original_operation(tmp_path, registry):
    FakeProvider.fail_poll = {"b"}
    first = runner(tmp_path, registry, names=("a", "b"))
    assert not first.run()["success"]
    saved = receipt(tmp_path, "a")
    accepted = saved["operation"]["id"]
    damaged = Path(saved["bundle"]["outputs"]["media"]["uri"])
    damaged.write_bytes(b"damaged")
    FakeProvider.fail_poll.clear()

    second = runner(tmp_path, registry, names=("a", "b"), max_new_tasks=0)
    assert second.run()["success"]
    assert FakeProvider.submissions == ["a", "b"]
    assert [operation for case, operation in FakeProvider.collections if case == "a"] == [accepted, accepted]
    assert receipt(tmp_path, "a")["operation"]["id"] == accepted


def test_group_exclusions_preserve_successful_media_and_refuse_an_empty_scoring_cohort(tmp_path, registry):
    FakeProvider.rejections = {"g/1": "content_filter"}
    run = runner(tmp_path / "mixed", registry, benchmark=GroupBenchmark,
                 names=("g/0", "g/1", "h/0", "h/1"))
    report = run.run()
    assert report["success"]
    assert report["predictions"] == 3
    assert MediaBenchmark.evaluations == [("h/0", "h/1")]
    cohort = coverage(run)
    assert (cohort["selected_cases"], cohort["scored_cases"], cohort["unscored_cases"]) == (4, 2, 1)
    assert cohort["generation_coverage"] == 0.5
    assert {item["case_id"]: item["category"] for item in cohort["excluded_samples"]} == {
        "g/1": "content_rejection", "g/0": "incomplete_group",
    }
    records = read_jsonl(run.run_dir / "artifacts/predictions.jsonl")
    successful = next(row for row in records if row["case_id"] == "g/0")
    assert Path(successful["outputs"]["media"]["uri"]).read_bytes() == b"generated:g/0"

    empty = runner(tmp_path / "empty", registry, benchmark=GroupBenchmark, names=("g/0", "g/1"))
    report = empty.run()
    assert not report["success"]
    assert report["predictions"] == 1
    assert report["metrics"] == {}
    assert "no scoreable samples" in report["stages"]["evaluate"]["error"]
    assert not (empty.run_dir / "result.json").exists()
    assert MediaBenchmark.evaluations == [("h/0", "h/1")]
    assert (empty.run_dir / "artifacts/predictions.jsonl").is_file()
