from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import os
import threading

import pytest

from worldaakit.adapter import AsyncModelAdapter, BenchmarkAdapter, Excluded
from worldaakit.options import Option
from worldaakit.api.driver import (
    GenerationPending, GenerationRejected, SubmissionPolicy, SubmissionStopped,
    error_message, predict_async, run_async,
)
from worldaakit.context import state_dir
from worldaakit.contracts import Artifact, ArtifactBundle, Operation, Request
from worldaakit.io import read_json, write_json
from worldaakit._engine.runtime import RuntimeCancelled


class APIModel(AsyncModelAdapter):
    id = "driver-fixture"
    options = {"cancel": Option(), "fail_poll": Option(), "fail_submit": Option(), "reject": Option()}
    version = "1"
    endpoints = {"generate": {
        "protocol": "fixture.async", "inputs": {
            "prompt": "core.text", "image": "core.binary?", "source": "core.json?",
        }, "outputs": {"output": "core.binary"},
    }}
    events = []
    submit_hook = None

    def start(self, context):
        super().start(context)
        self.events.append(("start", None))

    def submit(self, request):
        self.events.append(("submit", request.case_id))
        if type(self).submit_hook is not None:
            type(self).submit_hook(request)
        if self.options.get("reject") == request.case_id:
            raise GenerationRejected("not allowed " + os.environ.get("DRIVER_TEST_KEY", ""), code="policy")
        if self.options.get("fail_submit") == request.case_id:
            raise OSError("connection lost after acceptance")
        return Operation("job-" + request.case_id, metadata={"request": request.to_dict()})

    def poll(self, operation):
        self.events.append(("poll", operation.id))
        if self.options.get("cancel"):
            raise RuntimeCancelled("explicit cancellation")
        if self.options.get("fail_poll"):
            raise OSError("polling outage")
        return replace(operation, state="completed")

    def collect(self, operation):
        self.events.append(("collect", operation.id))
        request = Request.from_dict(operation.metadata["request"])
        output = self.context.run_dir / (operation.id + ".bin")
        output.write_bytes(b"complete")
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
            outputs={"output": Artifact.file("core.binary", output)})

    def close(self):
        self.events.append(("close", None))
        super().close()


@pytest.fixture(autouse=True)
def clear_events():
    APIModel.events = []
    APIModel.submit_hook = None


def request(case="a", **inputs):
    return Request(case, "generate", {"prompt": Artifact.value("core.text", "hello"), **inputs},
                   ("output",), id="request-" + case)


def model(tmp_path, **options):
    value = APIModel(options)
    value.start(SimpleNamespace(run_dir=tmp_path))
    return value


def invoke(value, tmp_path, item=None, policy=None):
    return predict_async(value, item or request(), directory=tmp_path / "receipts",
                         policy=policy or SubmissionPolicy(0), poll_interval_seconds=0)


def test_unknown_submission_keeps_intent_and_never_posts_again(tmp_path):
    def check_intent(_):
        receipt, = (tmp_path / "receipts").glob("*.json")
        assert read_json(receipt)["submission_pending"] is True
    APIModel.submit_hook = check_intent
    with pytest.raises(OSError, match="after acceptance"):
        invoke(model(tmp_path, fail_submit="a"), tmp_path)
    with pytest.raises(RuntimeError, match="outcome unknown"):
        invoke(model(tmp_path), tmp_path)
    assert APIModel.events.count(("submit", "a")) == 1


def test_accepted_job_resumes_without_consuming_exhausted_budget(tmp_path):
    with pytest.raises(OSError, match="polling outage"):
        invoke(model(tmp_path, fail_poll=True), tmp_path)
    budget = SubmissionPolicy(0, 0)
    bundle = invoke(model(tmp_path), tmp_path, policy=budget)
    assert Path(bundle.outputs["output"].uri).read_bytes() == b"complete"
    assert budget.created == 0
    assert APIModel.events.count(("submit", "a")) == 1


def test_collected_receipt_checks_media_and_recollects_only_the_same_job(tmp_path):
    bundle = invoke(model(tmp_path), tmp_path)
    invoke(model(tmp_path), tmp_path)
    assert APIModel.events.count(("collect", "job-a")) == 1
    Path(bundle.outputs["output"].uri).write_bytes(b"corrupt")
    recovered = invoke(model(tmp_path), tmp_path, policy=SubmissionPolicy(0, 0))
    assert Path(recovered.outputs["output"].uri).read_bytes() == b"complete"
    assert APIModel.events.count(("submit", "a")) == 1
    assert APIModel.events.count(("collect", "job-a")) == 2
    receipt, = (tmp_path / "receipts").glob("*.json")
    row = read_json(receipt)
    row["bundle"]["outputs"]["output"]["sha256"] = None
    write_json(receipt, row)
    invoke(model(tmp_path), tmp_path)
    assert APIModel.events.count(("collect", "job-a")) == 3


def test_rejection_is_durable_before_outcome_callback_and_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVER_TEST_KEY", "private-value")
    value = model(tmp_path, reject="a", api_key_env="DRIVER_TEST_KEY")
    with pytest.raises(GenerationRejected):
        invoke(value, tmp_path)
    receipt, = (tmp_path / "receipts").glob("*.json")
    assert "private-value" not in receipt.read_text()
    with pytest.raises(GenerationRejected, match="REDACTED") as caught:
        invoke(model(tmp_path), tmp_path)
    assert caught.value.code == "policy"
    assert APIModel.events.count(("submit", "a")) == 1


def test_receipt_identity_uses_file_bytes_and_preserves_json_source_fields(tmp_path):
    first, relocated = tmp_path / "first.bin", tmp_path / "relocated.bin"
    first.write_bytes(b"image")
    relocated.write_bytes(first.read_bytes())
    item = request(image=Artifact.file("core.binary", first),
                   source=Artifact.value("core.json", {"source": "original"}))
    invoke(model(tmp_path), tmp_path, item)
    moved = replace(item, inputs={**item.inputs, "image": Artifact.file("core.binary", relocated)})
    invoke(model(tmp_path), tmp_path, moved)
    assert APIModel.events.count(("submit", "a")) == 1
    changed = replace(moved, inputs={**moved.inputs, "source": Artifact.value("core.json", {"source": "changed"})})
    invoke(model(tmp_path), tmp_path, changed)
    relocated.write_bytes(b"different pixels")
    invoke(model(tmp_path), tmp_path, moved)
    assert APIModel.events.count(("submit", "a")) == 3
    assert len(list((tmp_path / "receipts").glob("*.json"))) == 3


def test_receipt_identity_mismatch_never_authorizes_a_new_submission(tmp_path):
    invoke(model(tmp_path), tmp_path)
    receipt, = (tmp_path / "receipts").glob("*.json")
    row = read_json(receipt)
    row["identity"]["request"] = "wrong-content"
    write_json(receipt, row)
    with pytest.raises(ValueError, match="identity differs"):
        invoke(model(tmp_path), tmp_path)
    assert APIModel.events.count(("submit", "a")) == 1


@pytest.mark.parametrize("managed", (False, True))
def test_concurrent_invocations_cannot_own_one_receipt(tmp_path, managed):
    entered, release = threading.Event(), threading.Event()
    def block_submit(_):
        entered.set()
        assert release.wait(5)
    APIModel.submit_hook = block_submit
    first_model, second_model = model(tmp_path), model(tmp_path)
    first_model.manages_submission_policy = second_model.manages_submission_policy = managed
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(invoke, first_model, tmp_path)
        try:
            assert entered.wait(5)
            with pytest.raises(GenerationPending, match="owns receipt"):
                invoke(second_model, tmp_path)
        finally:
            release.set()
        first.result(timeout=5)
    assert APIModel.events.count(("submit", "a")) == 1


def test_managed_adapter_remains_the_only_receipt_owner(tmp_path):
    class Managed(APIModel):
        manages_submission_policy = True
        def submit(self, item):
            self.submission_policy.authorize()
            return super().submit(item)
    value = Managed()
    value.start(SimpleNamespace(run_dir=tmp_path))
    policy = SubmissionPolicy(0, 1)
    invoke(value, tmp_path, policy=policy)
    assert value.submission_policy is policy
    assert policy.created == 1
    assert list((tmp_path / "receipts").glob("*.lock"))
    assert not list((tmp_path / "receipts").glob("*.json"))


def test_concurrent_workers_share_budget_publish_in_order_and_close(tmp_path):
    items = tuple(request(str(index)) for index in range(12))
    policy = SubmissionPolicy(0, 3)
    def failed(worker, item, error):
        assert worker.context is not None
        assert isinstance(error, SubmissionStopped)
        return (item.case_id, "deferred")
    outcomes = run_async(APIModel(), items, SimpleNamespace(run_dir=tmp_path),
        directory=tmp_path / "receipts", policy=policy, concurrency=4,
        poll_interval_seconds=0, on_result=lambda item, bundle: (item.case_id, "complete"),
        on_error=failed)
    assert [row[0] for row in outcomes] == [item.case_id for item in items]
    assert sum(row[1] == "complete" for row in outcomes) == policy.created == 3
    assert APIModel.events.count(("close", None)) == len(items)


def test_fatal_callback_stops_new_posts_but_drains_later_accepted_jobs(tmp_path):
    with pytest.raises(OSError):
        invoke(model(tmp_path, fail_poll=True), tmp_path, request("accepted"))
    saved = []
    def failed(worker, item, error):
        raise error
    with pytest.raises(OSError, match="after acceptance"):
        run_async(APIModel({"fail_submit": "fatal"}),
            (request("fatal"), request("accepted"), request("unattempted")),
            SimpleNamespace(run_dir=tmp_path), directory=tmp_path / "receipts",
            policy=SubmissionPolicy(0), concurrency=1, poll_interval_seconds=0,
            on_result=lambda item, bundle: saved.append(item.case_id), on_error=failed)
    assert saved == ["accepted"]
    assert ("submit", "unattempted") not in APIModel.events
    assert APIModel.events.count(("submit", "accepted")) == 1


def test_explicit_cancellation_is_not_classified_as_sample_failure(tmp_path):
    policy = SubmissionPolicy(0)
    failures = []
    with pytest.raises(RuntimeCancelled):
        run_async(APIModel({"cancel": True}), (request(),), SimpleNamespace(run_dir=tmp_path),
            directory=tmp_path / "receipts", policy=policy,
            on_result=lambda item, bundle: bundle,
            on_error=lambda worker, item, error: failures.append(error))
    assert policy.cancelled.is_set()
    assert failures == []


@pytest.mark.parametrize("generation_fails", (False, True))
def test_cleanup_failure_preserves_completed_result_and_original_error(tmp_path, generation_fails):
    class FailingClose(APIModel):
        def close(self):
            super().close()
            raise RuntimeError("cleanup failed")
    published = []
    def failed(worker, item, error):
        raise error
    options = {"fail_submit": "a"} if generation_fails else {}
    with pytest.raises((OSError, RuntimeError), match="after acceptance" if generation_fails else "cleanup failed"):
        run_async(FailingClose(options), (request(),), SimpleNamespace(run_dir=tmp_path),
            directory=tmp_path / "receipts", policy=SubmissionPolicy(0),
            on_result=lambda item, bundle: published.append(bundle), on_error=failed)
    assert len(published) == (0 if generation_fails else 1)
    if not generation_fails:
        invoke(model(tmp_path), tmp_path)
        assert APIModel.events.count(("submit", "a")) == 1


def test_error_redaction_reads_only_the_configured_secret(monkeypatch):
    monkeypatch.setenv("DRIVER_TEST_KEY", "secret-value")
    assert error_message(RuntimeError("failed secret-value"), {"api_key_env": "DRIVER_TEST_KEY"}) == "failed [REDACTED]"
    assert error_message(RuntimeError("plain"), {}) == "plain"


class APIBenchmark(BenchmarkAdapter):
    id = "driver-benchmark"
    version = "1"
    protocol = "fixture.async"
    inputs = {"prompt": "core.text"}
    outputs = {"output": "core.binary"}

    def cases(self, context):
        for case_id in ("a", "b", "c"):
            yield self.case(case_id, inputs={"prompt": "hello"})

    def evaluate(self, cases, predictions, context):
        assert all(Path(item.outputs["output"].uri).read_bytes() == b"complete" for item in predictions)
        return {"scored": len(cases)}


def runner(tmp_path, model_type=APIModel, **options):
    from worldaakit.registry import Registry
    from worldaakit.runner import EvaluationRunner
    registry = Registry()
    registry.register_model(model_type, source=__name__)
    registry.register_benchmark(APIBenchmark, source=__name__)
    return EvaluationRunner(model=model_type.id, benchmark=APIBenchmark.id,
                            model_options=options, registry=registry, output_dir=tmp_path)


def test_normal_runner_resumes_missing_samples_and_recollects_corrupt_completion(tmp_path):
    first = runner(tmp_path, max_new_tasks=1).run()
    assert first["success"] is False
    first_output, = tmp_path.rglob("job-a.bin")
    first_output.write_bytes(b"corrupt")
    second = runner(tmp_path, max_new_tasks=2).run()
    assert second["success"] is True
    assert second["metrics"] == {"scored": 3.0}
    assert APIModel.events.count(("submit", "a")) == 1
    assert APIModel.events.count(("collect", "job-a")) == 2
    assert sum(name == "submit" for name, _ in APIModel.events) == 3


def test_normal_runner_scores_only_approved_exclusions_and_records_coverage(tmp_path):
    class ModeratedModel(APIModel):
        @classmethod
        def classify(cls, error, *, options=None):
            if isinstance(error, GenerationRejected):
                return Excluded(error.code, str(error))
            return super().classify(error, options=options)
    result = runner(tmp_path, ModeratedModel, reject="a").run()
    assert result["success"] is True
    assert result["metrics"] == {"scored": 2.0}
    report, = tmp_path.rglob("result.json")
    coverage = read_json(report)["metadata"]["generation_coverage"]
    assert coverage["selected_cases"] == 3
    assert coverage["scored_cases"] == 2
    assert coverage["rejected_cases"] == 1
    repeated = runner(tmp_path, ModeratedModel, reject="a").run()
    assert repeated["success"] is True
    assert APIModel.events.count(("submit", "a")) == 1


def test_normal_runner_unknown_rejections_never_shrink_score_denominator(tmp_path):
    result = runner(tmp_path, reject="a").run()
    assert result["success"] is False
    assert result["metrics"] == {}
    runner(tmp_path, reject="a").run()
    assert APIModel.events.count(("submit", "a")) == 1


def test_video_client_direct_invoke_uses_shared_driver_and_model_identity(tmp_path):
    from worldaakit.models._shared.video_api import VideoTaskClient

    class VideoAPIModel(VideoTaskClient, APIModel):
        submit, poll, collect = APIModel.submit, APIModel.poll, APIModel.collect
        def payload(self, request):
            return {}

    def generate(name, *, reuse=True, base_url="https://video.example/v1"):
        directory = tmp_path / name
        directory.mkdir()
        value = VideoAPIModel({"base_url": base_url, "max_new_tasks": 1})
        value.start(SimpleNamespace(run_dir=directory, reuse_results=reuse,
                                    state_dir=lambda name: state_dir(tmp_path / ".state", name)))
        try:
            return value.invoke(request())
        finally:
            value.close()

    first = generate("one")
    repeated = generate("two")
    assert first == repeated
    assert APIModel.events.count(("submit", "a")) == 1
    generate("three", base_url="https://other.example/v1")
    assert APIModel.events.count(("submit", "a")) == 2
    generate("four", reuse=False)
    assert APIModel.events.count(("submit", "a")) == 3


def test_video_client_retries_only_transient_reads_of_an_accepted_task(monkeypatch):
    from worldaakit.api.http import HttpStatusError, HttpTransportError
    from worldaakit.models._shared import video_api

    monkeypatch.setattr(video_api.time, "sleep", lambda seconds: None)
    failures = [HttpStatusError("GET", 503, "busy"), HttpTransportError("GET", TimeoutError(), "timed out",
                                                                        timeout=1, elapsed=1, phase="read")]

    def flaky():
        if failures:
            raise failures.pop(0)
        return {"status": "succeeded"}

    assert video_api.VideoTaskClient._read(flaky) == {"status": "succeeded"}
    calls = []

    def missing():
        calls.append(1)
        raise HttpStatusError("GET", 404, "no such task")

    with pytest.raises(HttpStatusError):
        video_api.VideoTaskClient._read(missing)
    assert len(calls) == 1  # a definite answer is not retried
