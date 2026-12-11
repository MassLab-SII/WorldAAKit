from dataclasses import replace
import base64
import json
import io
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import av
from PIL import Image
import pytest

from worldaakit.adapter import Deferred
from worldaakit.api.driver import GenerationPending, SubmissionPolicy, SubmissionStopped, operation_scope, predict_async
from worldaakit.api.http import HttpClient, HttpStatusError, HttpTransportError
from worldaakit.contracts import Artifact, Request
from worldaakit.models.muse_video import MuseVideo, _inspect_video
from worldaakit.registry import Registry
from worldaakit.suite import load_suite

GATEWAY = "https://gateway.example/v1"


def request(endpoint="t2v", **parameters):
    return Request("cat", endpoint, {"prompt": Artifact.value("core.text", "A cat walks.")},
                   ("video",), id="request-cat", parameters=parameters)


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_VIDEO_API_KEY", "test-private-key")
    monkeypatch.delenv("MUSE_VIDEO_BASE_URL", raising=False)
    value = MuseVideo({"base_url": GATEWAY, "poll_interval_seconds": 0,
                       "max_retries": 1, "retry_interval_seconds": 0})
    value.start(SimpleNamespace(run_dir=tmp_path,
                               output_path=lambda req, name: tmp_path / name, log=Mock()))
    value._http = Mock(base_url=GATEWAY)
    value.submission_policy = SubmissionPolicy(0)
    yield value
    value.close()


def queued():
    return {"id": "task_123", "status": "queued", "seconds": "4", "size": "1280x720"}


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "fixture.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for _ in range(3):
            frame = av.VideoFrame.from_image(Image.new("RGB", (16, 16), "red"))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_discovery_and_native_defaults():
    assert Registry.discover(strict=True).model("muse-video") is MuseVideo
    for name in ("t2v", "i2v"):
        endpoint = MuseVideo.spec().endpoint(name)
        assert endpoint.resolve_parameters({"seed": 42, "frames": 81, "steps": 30}) == {
            "seconds": 4, "size": "1280x720",
        }
        for parameters in ({"seconds": 3}, {"seconds": 31}, {"duration": 5},
                           {"seed": 42}, {"size": "1024x1024"}, {"resolution": "1080p"}):
            with pytest.raises(ValueError):
                endpoint.resolve_parameters(overrides=parameters)


def test_environment_precedence_and_no_secret_in_options(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_VIDEO_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("MUSE_VIDEO_API_KEY", "test-private-key")
    value = MuseVideo()
    value.start(SimpleNamespace(run_dir=tmp_path))
    assert value._http.base_url == "https://gateway.example/v1"
    assert value._http.secret == "test-private-key"
    assert "test-private-key" not in json.dumps(value.options)
    assert value.requirements_for_run()["assets-muse-video"]["secrets"] == ["MUSE_VIDEO_API_KEY"]
    explicit = "https://other-gateway.example/v1"
    assert MuseVideo({"base_url": explicit}).options["base_url"] == explicit
    value.close()
    assert value._http is None


def test_no_default_relay_or_invented_official_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_VIDEO_BASE_URL", raising=False)
    value = MuseVideo()
    assert value.options["base_url"] is None
    assert value.metadata["official_api"] is False
    with pytest.raises(ValueError, match="MUSE_VIDEO_BASE_URL"):
        value.start(SimpleNamespace(run_dir=tmp_path))
    assert value._http is None


def test_payload_and_image_bytes_are_preserved(model, tmp_path):
    image = tmp_path / "first.png"
    Image.new("RGB", (32, 18), "blue").save(image)
    item = replace(request("i2v", seconds=7, size="720x1280"), inputs={
        **request().inputs, "image": Artifact.file("core.image", image),
    })
    body = model.payload(item)
    assert body == {"model": "muse-video", "prompt": "A cat walks.", "seconds": "7",
                    "size": "720x1280",
                    "input_reference": "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()}
    assert "duration" not in body and "seed" not in body
    for ref in (body["input_reference"], "https://images.example/frame.png?signature=abc"):
        remote = replace(item, inputs={**item.inputs, "image": Artifact("core.image", data=ref)})
        assert model.payload(remote)["input_reference"] == ref


def test_physics_iq_config_matches_historical_request(model, tmp_path):
    kit = Path(__file__).resolve().parents[2]
    run = load_suite(kit / "examples/physics-iq-verified/physics-iq-muse-video-verified.yaml").runs[0]
    assert run.model.id == "muse-video"
    assert run.model.parameters == {"seconds": 5, "size": "1280x720"}
    assert run.benchmark.options["prompt_setting"] == "bpp"
    assert run.benchmark.options["take"] == 1
    image = tmp_path / "first.jpg"
    Image.new("RGB", (32, 18), "blue").save(image)
    item = replace(request("i2v", **run.model.parameters), inputs={
        **request().inputs, "image": Artifact.file("core.image", image),
    })
    body = model.payload(item)
    assert set(body) == {"model", "prompt", "seconds", "size", "input_reference"}
    assert (body["model"], body["seconds"], body["size"]) == ("muse-video", "5", "1280x720")


def test_preflight_rejects_bad_prompt_and_unsupported_images(model, tmp_path):
    for prompt in ("", " ", "a" * 4001):
        with pytest.raises(ValueError, match="prompt"):
            model.validate_generation_request(replace(request(), inputs={"prompt": Artifact.value("core.text", prompt)}))
    image = tmp_path / "first.gif"
    Image.new("RGB", (16, 16)).save(image)
    for ref in (str(image), "data:image/gif;base64,AAAA", "data:image/png;base64,?invalid"):
        item = replace(request("i2v"), inputs={**request().inputs, "image": Artifact("core.image", data=ref)})
        with pytest.raises(ValueError):
            model.validate_generation_request(item)
    model._http.json.assert_not_called()


def invoke(model, tmp_path, *, policy=None, **kwargs):
    return predict_async(model, request(), directory=tmp_path / "receipts",
                         policy=policy or SubmissionPolicy(0), poll_interval_seconds=0, **kwargs)


def timeout(method="GET"):
    return HttpTransportError(method, TimeoutError("read timed out"), "read timed out",
                              timeout=120, elapsed=123, phase="open")


def test_accepted_task_resumes_and_downloads_without_new_post(model, tmp_path, video):
    model._http.json.side_effect = [queued(), OSError("poll outage")]
    with pytest.raises(OSError, match="poll outage"):
        invoke(model, tmp_path)
    model._http.json.assert_any_call("POST", "/videos", model.payload(request()))
    model._http.json.reset_mock()
    model._http.json.side_effect = [{**queued(), "status": "in_progress"},
                                   {**queued(), "status": "completed"}]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    bundle = invoke(model, tmp_path)
    assert all(call.args[0] == "GET" for call in model._http.json.call_args_list)
    model._http.download.assert_called_once_with("/videos/task_123/content", tmp_path / "video.mp4")
    assert bundle.provenance["parameters"]["seconds"] == 4
    assert bundle.provenance["media"]["duration_seconds"] == 1.5
    assert bundle.provenance["media"]["decoded_frames"] == 3
    assert bundle.request_id == "request-cat"
    invoke(model, tmp_path)
    assert model._http.download.call_count == 1
    # A damaged cached artifact causes re-collection of the accepted task only.
    Path(bundle.outputs["video"].uri).write_bytes(b"damaged")
    invoke(model, tmp_path)
    assert model._http.download.call_count == 2
    assert all(call.args[0] == "GET" for call in model._http.json.call_args_list)


@pytest.mark.parametrize("response", [OSError("POST timed out"), timeout("POST"),
                                      HttpStatusError("POST", 503, "unavailable"), {"status": "queued"}])
def test_ambiguous_post_is_never_repeated(model, tmp_path, response):
    model._http.json.side_effect = [response]
    with pytest.raises((OSError, RuntimeError)):
        invoke(model, tmp_path)
    with pytest.raises(RuntimeError, match="outcome unknown"):
        invoke(model, tmp_path)
    assert model._http.json.call_count == 1


@pytest.mark.parametrize("code", ["video_generation_failed", "video_rejected", "invalid_request"])
def test_failure_is_retained_and_never_resubmitted_or_excluded(model, tmp_path, code):
    model._http.json.side_effect = [queued(), {**queued(), "status": "failed", "error": f"[{code}] failed"}]
    for _ in range(2):
        with pytest.raises(RuntimeError, match=code) as caught:
            invoke(model, tmp_path)
        outcome = model.classify(caught.value)
        assert isinstance(outcome, Deferred)
        assert not outcome.stop
    assert model._http.json.call_count == 2
    model._http.download.assert_not_called()


@pytest.mark.parametrize("failure", ["task_failed", "post_timeout", "post_gateway_timeout"])
def test_failed_task_does_not_stop_later_samples_or_authorize_resubmission(model, tmp_path, video, monkeypatch, failure):
    from worldaakit._engine.predictions import async_predictions

    http = model._http
    if failure == "post_timeout":
        first = [timeout("POST")]
    elif failure == "post_gateway_timeout":
        first = [HttpStatusError("POST", 504, "Gateway timeout")]
    else:
        first = [queued(), {**queued(), "status": "failed", "error": {"code": "invalid_request", "http_status": 400}}]
    http.json.side_effect = [*first,
        {**queued(), "id": "task_good"}, {**queued(), "id": "task_good", "status": "completed"},
    ]
    http.download.side_effect = lambda url, output: shutil.copyfile(video, output)

    def start(worker, context):
        worker.context, worker._http = context, http

    monkeypatch.setattr(MuseVideo, "start", start)
    run = SimpleNamespace(
        run_dir=tmp_path, state_dir=lambda name: tmp_path / name, benchmark_spec=SimpleNamespace(id="fixture"),
        output_path=lambda req, name: tmp_path / (req.case_id + "-" + name),
        log=Mock(), report_progress=Mock(), submission_policy=SubmissionPolicy(0, 2),
    )
    context = SimpleNamespace(services={"run": run, "endpoint": model.spec().endpoint("t2v")},
                              resume=True, run_dir=tmp_path, history=None)
    stage = SimpleNamespace(cache=SimpleNamespace(enabled=True), params={})
    requests = (request(), replace(request(), case_id="good", id="request-good"))
    for _ in range(2):
        with pytest.raises(GenerationPending, match="Inference incomplete"):
            async_predictions(context, stage, model, requests)
    assert run.submission_policy.created == 2
    assert sum(call.args[0] == "POST" for call in http.json.call_args_list) == 2
    assert http.download.call_count == 1
    outcomes = list(tmp_path.glob("operations/*/outcomes/*.json"))
    assert len(outcomes) == 1
    assert json.loads(outcomes[0].read_text())["bundle"]["case_id"] == "good"
    errors = json.loads((tmp_path / "evidence/inference-errors.json").read_text())
    assert all(not error["fatal"] for error in errors)


@pytest.mark.parametrize("status", [401, 403])
def test_post_authentication_errors_still_stop_new_submissions(model, status):
    assert model.classify(HttpStatusError("POST", status, "authentication failed")) is None


def test_failed_samples_retry_only_on_later_runs_and_keep_history(model, tmp_path, video):
    model.options["retry_failed_samples"] = True
    model._http.json.side_effect = [
        queued(), {**queued(), "status": "failed", "error": "invalid_request"},
        {**queued(), "id": "task_retry"},
        {**queued(), "id": "task_retry", "status": "failed", "error": "upstream_unavailable"},
        {**queued(), "id": "task_final"}, {**queued(), "id": "task_final", "status": "completed"},
    ]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    for expected_count in (1, 2):
        policy = SubmissionPolicy(0, 10)
        with pytest.raises(GenerationPending):
            invoke(model, tmp_path, policy=policy)
        with pytest.raises(SubmissionStopped):
            invoke(model, tmp_path, policy=policy)
        assert policy.created == 1
        assert sum(c.args[0] == "POST" for c in model._http.json.call_args_list) == expected_count
    receipt, = (tmp_path / "receipts").glob("*.json")
    before = receipt.read_bytes()
    with pytest.raises(SubmissionStopped):
        invoke(model, tmp_path, policy=SubmissionPolicy(0, 0))
    assert receipt.read_bytes() == before
    assert invoke(model, tmp_path).status == "completed"
    archives = [json.loads(p.read_text()) for p in (tmp_path / "receipts/attempts").glob("*/*.json")]
    assert {d["operation"]["id"] for d in archives} == {"task_123", "task_retry"}
    assert invoke(model, tmp_path, policy=SubmissionPolicy(0, 0)).status == "completed"
    assert sum(c.args[0] == "POST" for c in model._http.json.call_args_list) == 3


def test_unknown_submission_retry_requires_new_run_and_keeps_intent(model, tmp_path, video):
    model.options["retry_unknown_submissions"] = True
    model._http.json.side_effect = [timeout("POST"), queued(), {**queued(), "status": "completed"}]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    policy = SubmissionPolicy(0, 10)
    with pytest.raises(HttpTransportError):
        invoke(model, tmp_path, policy=policy)
    with pytest.raises(SubmissionStopped):
        invoke(model, tmp_path, policy=policy)
    assert model._http.json.call_count == 1
    assert invoke(model, tmp_path, policy=SubmissionPolicy(0, 1)).status == "completed"
    archive, = (tmp_path / "receipts/attempts").glob("*/*.json")
    assert json.loads(archive.read_text())["submission_pending"] is True
    assert sum(c.args[0] == "POST" for c in model._http.json.call_args_list) == 2


def test_retry_flags_still_resume_running_task_without_new_post(model, tmp_path, video):
    model.options.update(retry_failed_samples=True, retry_unknown_submissions=True, max_retries=0)
    model._http.json.side_effect = [queued(), timeout(), {**queued(), "status": "completed"}]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    with pytest.raises(GenerationPending):
        invoke(model, tmp_path)
    assert invoke(model, tmp_path, policy=SubmissionPolicy(0, 0)).status == "completed"
    assert sum(c.args[0] == "POST" for c in model._http.json.call_args_list) == 1


def test_download_failure_resumes_collection_without_resubmission(model, tmp_path, video):
    model._http.json.side_effect = [queued(), {**queued(), "status": "completed"}]
    model._http.download.side_effect = HttpStatusError("GET", 503, "unavailable")
    with pytest.raises(GenerationPending, match="accepted task saved"):
        invoke(model, tmp_path)
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    invoke(model, tmp_path)
    assert model._http.json.call_count == 2


@pytest.mark.parametrize("failure", [timeout(), HttpStatusError("GET", 503, "unavailable")])
def test_poll_retries_only_get_and_completes_the_original_task(model, tmp_path, video, failure):
    model._http.json.side_effect = [queued(), failure, {**queued(), "status": "completed"}]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    assert invoke(model, tmp_path).status == "completed"
    assert [call.args[:2] for call in model._http.json.call_args_list] == [
        ("POST", "/videos"), ("GET", "/videos/task_123"), ("GET", "/videos/task_123"),
    ]
    model.context.log.assert_called_once()


def test_exhausted_get_retries_resume_without_spending_submission_budget(model, tmp_path, video):
    model._http.json.side_effect = [queued(), timeout(), timeout()]
    with pytest.raises(GenerationPending) as caught:
        invoke(model, tmp_path)
    assert isinstance(model.classify(caught.value), Deferred)
    model._http.json.reset_mock()
    model._http.json.side_effect = [{**queued(), "status": "completed"}]
    model._http.download.side_effect = lambda url, output: shutil.copyfile(video, output)
    assert invoke(model, tmp_path, policy=SubmissionPolicy(0, 0)).status == "completed"
    model._http.json.assert_called_once_with("GET", "/videos/task_123")


def test_download_timeout_retries_the_same_content_request(model, tmp_path, video):
    model._http.json.side_effect = [queued(), {**queued(), "status": "completed"}]
    calls = []

    def download(url, output):
        calls.append(url)
        if len(calls) == 1:
            raise timeout()
        return shutil.copyfile(video, output)

    model._http.download.side_effect = download
    assert invoke(model, tmp_path).status == "completed"
    assert calls == ["/videos/task_123/content"] * 2
    assert model._http.json.call_count == 2


def test_content_redirect_downloads_without_sending_the_api_key_to_storage(model, video):
    model._http.json.return_value = {**queued(), "status": "completed"}
    operation = model.submit(request())
    model._http = HttpClient(GATEWAY, api_key_env="MUSE_VIDEO_API_KEY")
    model._http.opener = Mock()
    storage = "https://storage.example/signed-video.mp4?signature=example"
    model._http.opener.open.side_effect = [
        HTTPError(GATEWAY + "/videos/task_123/content", 302, "Found",
                  {"Location": storage}, io.BytesIO(b"")),
        io.BytesIO(video.read_bytes()),
    ]
    assert model.collect(operation).status == "completed"
    first, second = [call.args[0] for call in model._http.opener.open.call_args_list]
    assert first.get_header("Authorization") == "Bearer test-private-key"
    assert second.full_url == storage
    assert second.get_header("Authorization") is None


@pytest.mark.parametrize("target", ["http://storage.example/video", "ftp://storage.example/video",
                                    "https://user:password@storage.example/video"])
def test_unsafe_download_redirects_are_rejected(model, target, tmp_path):
    model._http.url.side_effect = lambda path: GATEWAY + path
    model._http.download.side_effect = HttpStatusError("GET", 302, "Found", location=target)
    with pytest.raises(ValueError, match="HTTPS without URL credentials"):
        model._download("/videos/task_123/content", tmp_path / "video.mp4")
    assert model._http.download.call_count == 1


def test_download_redirects_have_a_finite_limit(model, tmp_path):
    model._http.url.side_effect = lambda path: path if path.startswith("https://") else GATEWAY + path
    model._http.download.side_effect = HttpStatusError("GET", 302, "Found", location="/loop")
    with pytest.raises(RuntimeError, match="redirect limit"):
        model._download("/videos/task_123/content", tmp_path / "video.mp4")
    assert model._http.download.call_count == 4


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_nontransient_get_errors_are_not_retried(model, tmp_path, status):
    model._http.json.side_effect = [queued(), HttpStatusError("GET", status, "failed")]
    with pytest.raises(HttpStatusError):
        invoke(model, tmp_path)
    assert model._http.json.call_count == 2


def test_cancellation_stops_get_retries(model, tmp_path):
    policy = SubmissionPolicy(0)

    def provider(method, path, *args):
        if method == "POST":
            return queued()
        policy.cancelled.set()
        raise timeout()

    model._http.json.side_effect = provider
    with pytest.raises(SubmissionStopped):
        invoke(model, tmp_path, policy=policy)
    assert model._http.json.call_count == 2


def test_get_retry_options_preserve_existing_operation_scope(model):
    changed = MuseVideo({**model.options, "max_retries": 5, "retry_interval_seconds": 20,
                         "retry_failed_samples": True, "retry_unknown_submissions": True})
    assert operation_scope(model) == operation_scope(changed)
    for value in (-1, True, 1.5):
        with pytest.raises((ValueError, TypeError)):
            MuseVideo({"max_retries": value})


def test_unknown_status_and_wrong_task_id_fail_loudly(model):
    model._http.json.return_value = queued()
    operation = model.submit(request())
    for task in ({**queued(), "status": "unknown"}, {**queued(), "id": "another-task"}):
        model._http.json.return_value = task
        with pytest.raises(RuntimeError):
            model.poll(operation)


def test_poll_interval_uses_cancel_aware_policy(model):
    model.options["poll_interval_seconds"] = 10
    model.submission_policy = Mock()
    model._http.json.return_value = queued()
    operation = model.submit(request())
    model.poll(operation)
    model.poll(operation)
    assert 0 < model.submission_policy.delay.call_args.args[0] <= 10


def test_non_video_download_is_rejected(tmp_path):
    path = tmp_path / "error.mp4"
    path.write_text('{"error": "not a video"}')
    with pytest.raises(av.error.InvalidDataError):
        _inspect_video(path)
