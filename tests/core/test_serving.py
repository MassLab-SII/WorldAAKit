"""`worldaakit serve` plus `endpoint_url`: the same model, evaluated over HTTP."""
from __future__ import annotations

import os
import threading

import pytest

from worldaakit import Artifact, BenchmarkAdapter, ModelAdapter
from worldaakit.options import Option
from worldaakit.api.http import HttpClient, HttpStatusError
from worldaakit.api.remote import RemoteModel
from worldaakit.api.server import ModelService, serve
from worldaakit.contracts import Request
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner

pytestmark = pytest.mark.slow


class FileModel(ModelAdapter):
    id = "serve-file-model"
    options = {"prefix": Option()}
    version = "1"
    endpoints = {"default": {"protocol": "fixture.caption",
                             "inputs": {"prompt": "core.text", "image": "core.image"},
                             "outputs": {"caption": "core.text", "mask": "core.image"}}}
    calls = []

    def predict_many(self, requests):
        type(self).calls.append([request.case_id for request in requests])
        results = []
        for request in requests:
            image = open(request.inputs["image"].uri, "rb").read()
            mask = self.context.output_path(request, "mask.png")
            mask.write_bytes(image[::-1])
            results.append({"caption": self.options.get("prefix", "") + request.inputs["prompt"].data,
                            "mask": Artifact.file("core.image", mask)})
        return results


class StepModel(ModelAdapter):
    id = "serve-step-model"
    version = "1"
    endpoints = {"default": {"protocol": "fixture.step", "inputs": {"state": "core.state"},
                             "outputs": {"action": "core.state"}, "stateful": True}}

    def reset(self, session_id):
        self.count = 0

    def sampling_state(self, restore=None):
        if restore is not None:
            self.count = restore["count"]
        return {"count": self.count}

    def predict(self, request):
        self.count += 1
        return {"action": [request.inputs["state"].data, self.count]}


class CaptionBenchmark(BenchmarkAdapter):
    id = "serve-caption-benchmark"
    options = {"data": Option()}
    version = "1"
    protocol = "fixture.caption"
    inputs = {"prompt": "core.text", "image": "core.image"}
    outputs = {"caption": "core.text", "mask": "core.image"}

    def cases(self, context):
        root = self.path("data")
        for index in range(3):
            image = root / f"{index}.png"
            image.write_bytes(bytes([index, 1, 2, 3]))
            yield self.case(str(index), inputs={"prompt": f"case {index}", "image": image})

    def evaluate(self, cases, predictions, context):
        masks = [open(p.outputs["mask"].uri, "rb").read() for p in predictions]
        return {"masks": float(sum(mask == bytes([3, 2, 1, int(p.case_id)]) for mask, p in zip(masks, predictions))),
                "captions": float(sum(p.outputs["caption"].data.endswith(p.case_id) for p in predictions))}


@pytest.fixture
def registry():
    FileModel.calls = []
    registry = Registry()
    for adapter in (FileModel, StepModel, CaptionBenchmark):
        (registry.register_benchmark if issubclass(adapter, BenchmarkAdapter) else registry.register_model)(
            adapter, source="fixture")
    return registry


@pytest.fixture
def server(tmp_path, registry):
    servers = []

    def start(model=FileModel.id, options=None, **kwargs):
        service = ModelService(model, options, output_dir=tmp_path / "server", registry=registry)
        started = threading.Event()
        holder = {}

        def ready(httpd):
            holder["httpd"] = httpd
            started.set()

        thread = threading.Thread(target=serve, args=(service,), kwargs={"port": 0, "ready": ready, **kwargs},
                                  daemon=True)
        thread.start()
        assert started.wait(10)
        servers.append(holder["httpd"])
        host, port = holder["httpd"].server_address[:2]
        return service, f"http://{host}:{port}"

    yield start
    for httpd in servers:
        httpd.shutdown()


def run(tmp_path, registry, output, **model_options):
    (tmp_path / "data").mkdir(exist_ok=True)
    return EvaluationRunner(model=FileModel.id, benchmark=CaptionBenchmark.id, registry=registry,
                            output_dir=tmp_path / output, model_options=model_options,
                            benchmark_options={"data": str(tmp_path / "data")}).run()


def test_remote_results_equal_local_ones_and_share_the_cache(tmp_path, registry, server):
    _, url = server()
    remote = run(tmp_path, registry, "remote", endpoint_url=url)
    local = run(tmp_path, registry, "local")
    assert remote["success"] and local["success"]
    assert remote["metrics"] == local["metrics"] == {"masks": 3.0, "captions": 3.0}
    assert sum(len(batch) for batch in FileModel.calls) == 6  # three served, three local
    again = run(tmp_path, registry, "local", endpoint_url=url)
    assert again["stages"]["predict"]["status"] == "cached"  # same identity as the local run
    assert sum(len(batch) for batch in FileModel.calls) == 6


def test_the_server_deduplicates_jobs_and_restarts_without_recomputing(tmp_path, registry, server):
    service, url = server()
    assert run(tmp_path, registry, "first", endpoint_url=url)["success"]
    EvaluationRunner(model=FileModel.id, benchmark=CaptionBenchmark.id, registry=registry,
                     output_dir=tmp_path / "second", model_options={"endpoint_url": url},
                     benchmark_options={"data": str(tmp_path / "data")}, reuse_results=False).run()
    assert sum(len(batch) for batch in FileModel.calls) == 3
    restarted = ModelService(FileModel.id, output_dir=tmp_path / "server", registry=registry)
    restarted.start()
    try:
        assert {job["state"] for job in restarted.jobs.values()} == {"succeeded"}
    finally:
        restarted.close()
    assert sum(len(batch) for batch in FileModel.calls) == 3


def test_a_server_with_other_result_options_is_refused(tmp_path, registry, server):
    _, url = server(options={"prefix": "served: "})
    report = run(tmp_path, registry, "mismatch", endpoint_url=url, prefix="local: ")
    assert not report["success"]
    assert "differ" in report["stages"]["predict"]["error"]
    assert FileModel.calls == []


def test_tokens_guard_remote_hosts_and_requests(tmp_path, registry, server, monkeypatch):
    with pytest.raises(ValueError, match="api-key-env"):
        serve(ModelService(FileModel.id, output_dir=tmp_path / "s", registry=registry), host="0.0.0.0")
    monkeypatch.setenv("SERVE_TOKEN", "fixture-token")
    _, url = server(api_key_env="SERVE_TOKEN")
    with pytest.raises(HttpStatusError) as caught:
        HttpClient(url).json("GET", "/v1/info")
    assert caught.value.status == 401
    assert HttpClient(url, api_key_env="SERVE_TOKEN").json("GET", "/v1/health") == {"status": "ok"}
    assert run(tmp_path, registry, "authorized", endpoint_url=url, api_key_env="SERVE_TOKEN")["success"]


def test_stateful_endpoints_reset_and_step_remotely(tmp_path, registry, server):
    _, url = server(model=StepModel.id)
    model = RemoteModel.of(StepModel)({"endpoint_url": url})
    context = EvaluationRunner(model=StepModel.id, benchmark=CaptionBenchmark.id, registry=registry,
                               output_dir=tmp_path / "steps")
    model.start(context)
    request = Request("case", "default", {"state": Artifact("core.state", data=5)}, ("action",))
    with pytest.raises(HttpStatusError, match="reset"):
        model.invoke(request)
    model.reset("episode-1")
    assert [model.invoke(request).outputs["action"].data for _ in range(2)] == [[5, 1], [5, 2]]
    model.reset("episode-2")
    assert model.invoke(request).outputs["action"].data == [5, 1]
    saved = model.sampling_state()
    model.invoke(request)
    assert model.sampling_state(saved) == {"count": 1}
    assert model.invoke(request).outputs["action"].data == [5, 2]
    assert os.environ.get("SERVE_TOKEN") is None
