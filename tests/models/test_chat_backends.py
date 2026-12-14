"""Named chat deployments, without a GPU or network calls."""
import json
import subprocess
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import pytest

from worldaakit import Artifact, BenchmarkAdapter, Request, Runtime
from worldaakit._engine.rollout import _lane_models, lane_specs
from worldaakit.api.http import HttpClient
from worldaakit.api.vllm import VllmServer
from worldaakit.models.qwen import Qwen3p5_9B
from worldaakit.protocols import CHAT
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner, LocalContext, ScoringSession

API = {"backend": "api", "base_url": "http://127.0.0.1:8000/v1"}
MESSAGES = [{"role": "user", "content": "A rolling ball"}]
QUESTION = Request("one", "chat", {"messages": Artifact.value("core.json", MESSAGES)}, ("message",), {})


@pytest.fixture(scope="module")
def registry():
    return Registry.discover(strict=True)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "weights"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": {"hidden_size": 4096, "num_hidden_layers": 32}}))
    return str(path)


@pytest.fixture
def calls(monkeypatch):
    requests = []

    def send(http, method, route, body):
        assert (method, route) == ("POST", "/chat/completions")
        requests.append((http, body))
        return {"model": body["model"], "usage": {"total_tokens": 7},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "scene()"}}]}

    monkeypatch.setattr(HttpClient, "json", send)
    return requests


@pytest.mark.parametrize("name", ["gpt-6-astra", "claude-fable-5.2", "deepseek-v4.1-flash",
                                  "qwen3.5-9b", "qwen3.8-27b"])
def test_gateway_preserves_registry_id(registry, name, tmp_path, monkeypatch, calls):
    monkeypatch.setenv("GATEWAY_KEY", "private-key")
    options = {"backend": "api", "api_format": "chat_completions", "base_url": "https://example.org/v1",
               "api_key_env": "GATEWAY_KEY", "model": "deployment"}
    with registry.model(name)(options) as model, patch.object(VllmServer, "start") as launch:
        assert model.runtime_for_run() == Runtime(secrets=("GATEWAY_KEY",))
        assert not model.execution
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        answer = model.invoke(QUESTION)
        launch.assert_not_called()
    (http, body), = calls
    assert http.headers["Authorization"] == "Bearer private-key"
    assert http.base_url == options["base_url"]
    assert body["model"] == "deployment" and body["messages"] == MESSAGES
    assert body["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in body
    assert answer.provenance["model"] == name
    assert answer.provenance["backend"] == "api" and answer.provenance["served_model"] == "deployment"
    assert "private-key" not in json.dumps(answer.to_dict())


@pytest.mark.parametrize("name", ["gpt-6-astra", "claude-fable-5.2", "deepseek-v4.1-flash", "qwen3.5-9b"])
def test_explicit_api_effort_wins(registry, name, tmp_path, calls):
    options = {**API, "api_format": "chat_completions", "reasoning_effort": "medium"}
    with registry.model(name)(options) as model:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        model.invoke(QUESTION)
        model.invoke(replace(QUESTION, parameters={"reasoning_effort": "low"}))
    assert [body["reasoning_effort"] for _, body in calls] == ["medium", "low"]


def test_api_effort_respects_template_and_profile_overrides(tmp_path, calls):
    for extra in ({"reasoning_effort": "medium"}, {"chat_template_kwargs": {"reasoning_effort": "low"}}):
        with Qwen3p5_9B({**API, "extra_body": extra}) as model:
            model.start(LocalContext(tmp_path, history_root=tmp_path))
            model.invoke(QUESTION)
    assert calls[0][1]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in calls[1][1]
    with Qwen3p5_9B({**API, "request_profile": "deepseek"}) as model:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        model.invoke(replace(QUESTION, parameters={"reasoning_effort": "low"}))
    assert calls[2][1]["reasoning_effort"] == "low"


@pytest.mark.parametrize("profile", [None, "deepseek"])
def test_template_effort_survives_rewrite_and_request_override(tmp_path, calls, profile):
    template = {"enable_thinking": True, "reasoning_effort": "low"}
    options = {**API, "request_profile": profile, "extra_body": {"chat_template_kwargs": template}}
    with Qwen3p5_9B(options) as model:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        for effort in (None, "medium", None):
            parameters = {"reasoning_effort": effort} if effort else {}
            result = model.invoke(replace(QUESTION, parameters=parameters))
            body = calls[-1][1]
            assert result.provenance["reasoning_effort"] == (effort or "low")
            if profile or effort:
                assert body["reasoning_effort"] == (effort or "low")
            else:
                assert "reasoning_effort" not in body
            if profile:
                assert "chat_template_kwargs" not in body
            else:
                assert body["chat_template_kwargs"] == ({"enable_thinking": True} if effort else template)
    assert template["reasoning_effort"] == "low"


def test_claude_stream_is_runtime_only(registry):
    chat = registry.model("claude-fable-5.2")
    option = chat.option_schema()["stream"]
    assert option.scope == "runtime"
    assert option.default is False


CLAUDE_START = b'data: {"type":"message_start","message":{"type":"message"}}\n'
CLAUDE_PARTIAL = (CLAUDE_START +
                  b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"partial"}}\n')
CLAUDE_END = b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n'
CLAUDE_OVERLOADED = b'data: {"type":"error","error":{"type":"overloaded_error"}}\n\n'


@pytest.mark.parametrize("first", [
    None,
    CLAUDE_OVERLOADED,
    b"",
    CLAUDE_PARTIAL,
    CLAUDE_PARTIAL + b'data: {"type":"message_del',
], ids=["http-529", "overloaded", "empty", "early-eof", "truncated-event"])
def test_claude_retries_transient_failures(registry, tmp_path, first):
    options = {**API, "stream": first is not None, "max_retries": 1}
    if first is None:
        failure = HTTPError(API["base_url"], 529, "busy", {}, BytesIO(b"busy"))
        ok = BytesIO(b'{"type":"message","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]}')
    else:
        failure = BytesIO(first)
        # A final stop_reason suffices even if the stream closes before message_stop.
        ok = BytesIO(CLAUDE_PARTIAL.replace(b"partial", b"ok") + CLAUDE_END)
    with registry.model("claude-fable-5.2")(options) as model, patch("worldaakit.api.chat.time.sleep"):
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        with patch.object(model.client.http.opener, "open", side_effect=[failure, ok]) as send:
            result = model.invoke(QUESTION)
    assert result.outputs["message"].data["content"] == "ok"
    assert result.provenance["attempts"] == send.call_count == 2
    assert send.call_args_list[0].args[0].data == send.call_args_list[1].args[0].data


@pytest.mark.parametrize("error, retries, attempts, match", [
    (b'data: {"type":"error","error":{"type":"invalid_request_error"}}\n', 2, 1, "invalid_request_error"),
    (b'data: invalid-json\n', 2, 1, "Expecting value"),
    (CLAUDE_PARTIAL + b'data: {"type":"message_stop"}\n', 2, 1, "without a stop reason"),
    (CLAUDE_OVERLOADED, 0, 1, "overloaded_error"),
    (CLAUDE_OVERLOADED, 2, 3, "overloaded_error"),
    (CLAUDE_PARTIAL, 0, 1, "without a complete message"),
    (CLAUDE_PARTIAL, 2, 3, "without a complete message"),
], ids=["invalid", "bad-json", "missing-reason", "overload-disabled", "overload-limit", "eof-disabled", "eof-limit"])
def test_claude_stream_retry_limits(registry, tmp_path, error, retries, attempts, match):
    options = {**API, "stream": True, "max_retries": retries}
    with registry.model("claude-fable-5.2")(options) as model, patch("worldaakit.api.chat.time.sleep"):
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        responses = [BytesIO(error) for _ in range(attempts)]
        with patch.object(model.client.http.opener, "open", side_effect=responses) as send:
            with pytest.raises(ValueError, match=match):
                model.invoke(QUESTION)
        assert send.call_count == attempts


def test_optional_message_content_survives_video_expansion(tmp_path, calls):
    messages = [{"role": "system"}, {"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "video:0"}}]}]
    inputs = {"messages": Artifact.value("core.json", messages),
              "videos": (Artifact.file("core.video", tmp_path / "input.mp4"),)}
    with patch("worldaakit.models._shared.hosted_chat.sample_video", return_value=[(0, 0, "data:image/png;base64,QQ==")]), \
            Qwen3p5_9B(API) as model:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        model.invoke(replace(QUESTION, inputs=inputs))
    assert calls[0][1]["messages"][0] == {"role": "system"}
    assert calls[0][1]["messages"][1]["content"][0]["type"] == "image_url"


@pytest.mark.parametrize("name", ["gpt-6-astra", "claude-fable-5.2", "deepseek-v4.1-flash"])
def test_api_only(registry, name):
    adapter = registry.model(name)
    assert adapter().backend == "api"
    with pytest.raises(ValueError, match="backend"):
        adapter({"backend": "vllm"})


@pytest.mark.parametrize("name, route, raw", [
    ("gpt-6-astra", "/responses", {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}),
    ("claude-fable-5.2", "/messages", {"type": "message", "stop_reason": "end_turn",
                                      "content": [{"type": "text", "text": "ok"}]}),
    ("deepseek-v4.1-flash", "/chat/completions", {"choices": [
        {"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}),
])
def test_native_exchange_is_the_wire_json(registry, name, route, raw, tmp_path):
    request = replace(QUESTION, parameters={"seed": 42, "temperature": 0.4, "max_tokens": 27})
    with registry.model(name)({**API, "record_exchange": True}) as model, \
            patch.object(HttpClient, "json", return_value=raw) as send:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        with pytest.warns(UserWarning, match="seed"):
            answer = model.invoke(request)
    method, path, payload = send.call_args.args
    assert (method, path) == ("POST", route)
    assert "seed" not in payload and request.parameters["seed"] == 42
    assert answer.provenance["exchange"] == {"request": payload, "response": raw}
    omitted = {"seed": 42} if route == "/chat/completions" else {"seed": 42, "temperature": 0.4}
    assert answer.provenance["omitted_parameters"] == omitted
    assert answer.outputs["message"].data["content"] == "ok"


def test_direct_batch_keeps_concurrent_exchanges_separate(tmp_path, monkeypatch):
    def respond(http, method, route, body):
        text = body["messages"][0]["content"]
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}

    monkeypatch.setattr(HttpClient, "json", respond)
    with Qwen3p5_9B({**API, "record_exchange": True}) as model:
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        requests = [replace(QUESTION, id=str(i), inputs={
            "messages": Artifact.value("core.json", [{"role": "user", "content": str(i)}])}) for i in range(6)]
        for i, answer in enumerate(model.invoke_many(requests)):
            exchange = answer.provenance["exchange"]
            assert exchange["request"]["messages"][0]["content"] == str(i)
            assert exchange["response"]["choices"][0]["message"]["content"] == str(i)


def test_scorer_records_deployment_on_first_call_and_replay(tmp_path, calls):
    context = LocalContext(tmp_path, history_root=tmp_path)
    for _ in range(2):
        model = Qwen3p5_9B({**API, "model": "chat-alias"})
        session = ScoringSession("judge", model, "chat", ("message",), {}, context=context)
        try:
            result = session.invoke({"messages": MESSAGES})
            assert result.provenance["backend"] == "api"
            assert result.provenance["api_format"] == "chat_completions"
            assert result.provenance["served_model"] == "chat-alias"
        finally:
            session.close()
    assert len(calls) == 1


@pytest.mark.parametrize("name, raw", [
    ("gpt-6-astra", {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}),
    ("claude-fable-5.2", {"type": "message", "stop_reason": "end_turn",
                          "content": [{"type": "text", "text": "ok"}]}),
    ("deepseek-v4.1-flash", {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}),
])
def test_missing_usage_is_unknown_and_cannot_fulfil_a_required_output(registry, name, raw, tmp_path):
    with registry.model(name)(API) as model, patch.object(HttpClient, "json", return_value=raw):
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        assert model.invoke(QUESTION).usage == {}
        with pytest.raises(ValueError, match="nonempty provider usage"):
            model.invoke(replace(QUESTION, outputs=("message", "usage")))


@pytest.mark.parametrize("usage, expected", [
    ({"input_tokens": 0}, {"prompt_tokens": 0}),
    ({"output_tokens": 4}, {"completion_tokens": 4}),
    ({"input_tokens": 3, "output_tokens": 0, "cache_read_input_tokens": 7},
     {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}),
])
def test_claude_partial_usage(registry, tmp_path, usage, expected):
    raw = {"type": "message", "content": [{"type": "text", "text": "ok"}], "usage": usage}
    with registry.model("claude-fable-5.2")(API) as model, patch.object(HttpClient, "json", return_value=raw):
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        assert model.invoke(QUESTION).usage == expected


def test_qwen_external_service_credentials_and_template(tmp_path, calls):
    remote = Qwen3p5_9B({**API, "base_url": "https://example.org/v1"})
    assert remote.runtime_for_run().secrets == ("QWEN_API_KEY",)
    with Qwen3p5_9B({**API, "enable_thinking": True, "extra_body": {"top_p": 0.9}}) as model:
        assert not model.runtime_for_run().secrets
        model.start(LocalContext(tmp_path, history_root=tmp_path))
        model.invoke(QUESTION)
    (http, body), = calls
    assert not http.secret
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["top_p"] == 0.9


@pytest.mark.parametrize("options, match", [
    ({"backend": "transformers"}, "backend"), ({"backend": "api"}, "base_url"),
    ({**API, "checkpoint": "/weights"}, "local options"), ({}, "checkpoint"),
    ({"checkpoint": "/weights", "base_url": API["base_url"]}, "backend=api"),
    ({"checkpoint": "/weights", "server_args": ["--host=0.0.0.0"]}, "managed"),
    ({"checkpoint": "/weights", "gpus": 3, "tensor_parallel_size": 2}, "groups"),
    ({"checkpoint": "/weights", "gpus": [], "gpus_per_worker": 2}, "unique"),
    ({"checkpoint": "/weights", "gpus_per_worker": 1, "tensor_parallel_size": 2}, "agree"),
    ({**API, "api_format": "responses"}, "api_format"),
    ({**API, "extra_body": {"model": "other"}}, "extra_body"),
    ({**API, "enable_thinking": True, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
     "Conflicting"),
])
def test_invalid_backend_options(options, match):
    with pytest.raises(ValueError, match=match):
        Qwen3p5_9B(options)


@pytest.mark.parametrize("pinned", [False, True])
def test_libero_lanes_resolve_parallelism_after_overrides(registry, checkpoint, pinned):
    lanes = [{"gpu": 0, "model": {"tensor_parallel_size": 2}},
             {"gpu": 2, "model": {"gpus_per_worker": 2}}]
    if pinned:
        lanes[0]["model"]["gpus"] = "2,3"
        lanes[1]["model"]["gpus"] = "0,1"
    runner = EvaluationRunner(registry=registry, benchmark="libero", model=Qwen3p5_9B.id,
                              model_options={"checkpoint": checkpoint, "gpus": "0,1,2,3", "gpus_per_worker": 1},
                              benchmark_options={"lanes": lanes})
    base = runner.model
    assert "tensor_parallel_size" not in base.options
    workers = _lane_models(base, lane_specs(runner.benchmark, base))
    assert [m.execution["predict"].gpus for m in workers] == (["2,3", "0,1"] if pinned else ["0,1", "2,3"])
    for model in workers:
        command = model.server_command(model.path("checkpoint"), 40001)
        assert model.execution["predict"].gpus_per_replica == 2
        assert command[command.index("--tensor-parallel-size") + 1] == "2"
    assert base.execution["predict"].gpus_per_replica == 1
    with pytest.raises(ValueError, match="agree"):
        _lane_models(base, [{"model": {"tensor_parallel_size": 2, "gpus_per_worker": 1}}])


@pytest.mark.parametrize("overrides, expected", [
    ([{"gpus": "0"}, {"tensor_parallel_size": 2}], ["0", "1,2"]),
    ([{"gpus_per_worker": 2}, {"gpus": "0"}], ["1,2", "0"]),
    ([{}, {"gpus_per_worker": 2}], ["0", "1,2"]),
])
def test_mixed_lane_sizes_use_only_assigned_gpus(checkpoint, overrides, expected):
    base = Qwen3p5_9B({"checkpoint": checkpoint, "gpus": "0,1,2", "tensor_parallel_size": 1})
    workers = _lane_models(base, [{"model": item} for item in overrides])
    assert [worker.options["gpus"] for worker in workers] == expected
    assert [worker.execution["predict"].gpus for worker in workers] == expected
    assert base.options["gpus"] == "0,1,2"


def test_lane_gpu_shortage_fails_before_launch(checkpoint):
    base = Qwen3p5_9B({"checkpoint": checkpoint, "gpus": "0,1,2"})
    with pytest.raises(ValueError, match="exceed"):
        _lane_models(base, [{"model": {"gpus_per_worker": 2}}] * 2)


def test_local_worker_roundtrip(checkpoint, tmp_path, calls):
    model = Qwen3p5_9B({"checkpoint": checkpoint, "gpus": "2,3,4,5", "gpus_per_worker": 2,
                       "environment": "test-vllm", "server_args": ["--enforce-eager"]})
    spec = model.execution["predict"]
    assert spec.shard and spec.gpus == "2,3,4,5" and spec.gpus_per_replica == 2
    assert model.requirements_for_run()[model.runtime_id]["env_name"] == "test-vllm"
    assert model.content_identity()["config_sha256"]
    with patch("worldaakit.api.vllm.subprocess.Popen") as launch, \
            patch("worldaakit.api.vllm.free_port", return_value=40001), \
            patch("worldaakit.api.vllm.wait_for_server") as wait:
        launch.return_value.poll.return_value = None
        with Qwen3p5_9B(model.options) as worker:
            worker.start(LocalContext(tmp_path, history_root=tmp_path))
            with pytest.raises(RuntimeError, match="already started"):
                worker.start(LocalContext(tmp_path / "other", history_root=tmp_path))
            assert worker.context.work_dir == tmp_path
            launch.assert_called_once()
            answer = worker.invoke(QUESTION)
        launch.return_value.terminate.assert_called_once()
        wait.assert_called_once_with(launch.return_value, 40001, 900)
    command = launch.call_args.args[0]
    for flag, value in {"--model": checkpoint, "--tensor-parallel-size": "2",
                        "--served-model-name": model.id, "--host": "127.0.0.1", "--port": "40001"}.items():
        assert command[command.index(flag) + 1] == value
    assert command[-1] == "--enforce-eager"
    (http, body), = calls
    assert http.base_url == "http://127.0.0.1:40001/v1" and not http.secret
    assert body["model"] == model.id and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body
    assert answer.provenance["backend"] == "vllm" and answer.provenance["checkpoint"] == checkpoint


def test_foreign_health_endpoint_is_rejected_and_retried_once(checkpoint, tmp_path):
    first, second = Mock(pid=11), Mock(pid=12)
    first.poll.return_value = second.poll.return_value = None
    with patch("worldaakit.api.vllm.subprocess.Popen", side_effect=[first, second]), \
            patch("worldaakit.api.vllm.free_port", side_effect=[40001, 40002]), \
            patch("worldaakit.api.vllm.build_opener") as opener, \
            patch("worldaakit.api.vllm._owned_listener", side_effect=[False, True]):
        opener.return_value.open.return_value.__enter__.return_value.status = 200
        with Qwen3p5_9B({"checkpoint": checkpoint}) as model:
            model.start(LocalContext(tmp_path, history_root=tmp_path))
            first.terminate.assert_called_once()
            assert model.client.http.base_url == "http://127.0.0.1:40002/v1"
        second.terminate.assert_called_once()


def test_failed_start_reaps_server(checkpoint, tmp_path):
    with patch("worldaakit.api.vllm.subprocess.Popen") as launch, \
            patch("worldaakit.api.vllm.free_port", return_value=40001), \
            patch("worldaakit.api.vllm.wait_for_server", side_effect=TimeoutError):
        process = launch.return_value
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("vllm", 10), 0]
        with Qwen3p5_9B({"checkpoint": checkpoint}) as model, pytest.raises(TimeoutError):
            model.start(LocalContext(tmp_path, history_root=tmp_path))
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        assert process.wait.call_count == 2


class Question(BenchmarkAdapter):
    id = "one-question"
    protocol = CHAT.flags()

    def cases(self, context):
        for i in range(self.option("limit") or 1):
            yield self.case(str(i), inputs={"messages": MESSAGES})


def question_runner(tmp_path, options, **kwargs):
    registry = Registry()
    registry.register_model(Qwen3p5_9B, source="test")
    registry.register_benchmark(Question, source="test")
    return EvaluationRunner(model=Qwen3p5_9B.id, benchmark=Question.id, model_options=options,
                            registry=registry, output_dir=tmp_path, stop_after="predict", **kwargs)


def test_resume_reuses_existing_samples_across_deployments(checkpoint, tmp_path, monkeypatch, calls):
    monkeypatch.setattr(VllmServer, "runtime", Runtime())

    with patch.object(VllmServer, "start", return_value=HttpClient(API["base_url"])):
        assert question_runner(tmp_path, {"checkpoint": checkpoint}).run()["success"]
    assert question_runner(tmp_path, API).run()["stages"]["predict"]["status"] == "cached"
    assert len(calls) == 1
    extended = question_runner(tmp_path, {**API, "model": "new"}, benchmark_options={"limit": 2},
                               parameters={"seed": 7})
    assert extended.run()["success"]
    rows = (extended.run_dir / "artifacts/predictions.jsonl").read_text().splitlines()
    assert [json.loads(row)["provenance"]["backend"] for row in rows] == ["vllm", "api"]
    assert [body["model"] for _, body in calls] == [Qwen3p5_9B.id, "new"]


def test_resume_separates_named_experiments(tmp_path, calls):
    def run(alias, name, root=tmp_path):
        runner = question_runner(root, {**API, "model": alias}, display_name=name)
        assert runner.run()["success"]
        row = json.loads((runner.run_dir / "artifacts/predictions.jsonl").read_text())
        return row["provenance"]["served_model"]

    assert run("first", "baseline") == "first"
    assert run("second", "baseline") == "first"
    assert run("second", "comparison") == "second"
    assert run("third", "baseline", tmp_path / "new-output") == "third"
    assert [body["model"] for _, body in calls] == ["first", "second", "third"]


def test_fixed_record_dir_preserves_the_original_experiment(tmp_path, calls):
    fixed = tmp_path / "fixed"
    assert question_runner(tmp_path, API, record_dir=fixed).run()["success"]
    predictions = (fixed / "artifacts/predictions.jsonl").read_bytes()
    assert question_runner(tmp_path, {**API, "model": "new"}, record_dir=fixed, parameters={"seed": 7}).run()["success"]
    assert (fixed / "artifacts/predictions.jsonl").read_bytes() == predictions
    original = (fixed / "evidence/provenance.json").read_bytes()
    with pytest.raises(ValueError, match="record_dir belongs to another experiment"):
        question_runner(tmp_path, API, display_name="comparison", record_dir=fixed).run()
    assert (fixed / "evidence/provenance.json").read_bytes() == original
    assert len(calls) == 1
