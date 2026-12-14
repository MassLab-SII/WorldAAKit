"""Chat models: conversations, the chat completions wire format, candidate scores and vLLM serving."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from worldaakit.contracts import Artifact, Request
from worldaakit.api.chat import ChatCompletions, candidate_scores
from worldaakit.api.vllm import VllmChat
from worldaakit.benchmarks._shared.chat_judges import ChatJudge, OpenAIChat, conversation
from worldaakit.benchmarks._backends.phyground.judge import PHYJUDGE_REVISION, PhyJudge9B
from worldaakit.benchmarks._judge_template import Qwen3VL8BInstruct
from worldaakit.benchmarks._backends.worldolympiad.qwen_judge import Qwen3VLNative
from worldaakit.benchmarks._backends.worldmodelbench.judge import VilaEWM
from worldaakit.options import Option


def chat_request(root, *, system=None, images=0, video=False, candidates=None, outputs=("text",)):
    inputs = {"prompt": Artifact.value("core.text", "What is shown?")}
    if system:
        inputs["system"] = Artifact.value("core.text", system)
    if images:
        files = []
        for index in range(images):
            path = root / f"image-{index}.png"
            path.write_bytes(b"\x89PNG" + bytes([index]))
            files.append(Artifact.file("core.image", path))
        inputs["images"] = tuple(files)
    if video:
        path = root / "clip.mp4"
        path.write_bytes(b"video")
        inputs["video"] = Artifact.file("core.video", path)
    parameters = {"temperature": 0, "max_tokens": 8}
    if candidates:
        parameters["candidates"] = list(candidates)
    return Request(case_id="judge", endpoint="default", inputs=inputs, outputs=tuple(outputs), parameters=parameters)


class FakeHttp:
    def __init__(self, responses):
        self.responses, self.calls, self.base_url = list(responses), [], "http://127.0.0.1:1/v1"

    def json(self, method, path, body=None, **kwargs):
        self.calls.append((method, path, body))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class ConversationTest(unittest.TestCase):
    def test_media_precede_the_prompt_and_system_is_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            request = chat_request(Path(directory), system="Be strict.", images=2, video=True)
            messages = conversation(request)
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            self.assertEqual([p["type"] for p in messages[1]["content"]], ["image", "image", "video", "text"])
            self.assertEqual(messages[1]["content"][-1]["text"], "What is shown?")
            self.assertEqual(messages[0]["content"], [{"type": "text", "text": "Be strict."}])
            inline = Request(case_id="judge", endpoint="default", outputs=("text",),
                             inputs={"prompt": Artifact.value("core.text", "p"),
                                     "images": (Artifact.value("core.image", b"bytes"),)})
            with self.assertRaisesRegex(ValueError, "must be files"):
                conversation(inline)


class ChatCompletionsTest(unittest.TestCase):
    def test_body_reply_and_candidate_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = chat_request(root, images=1, candidates=["Yes", " yes", "no"], outputs=("text", "scores"))
            response = {"id": "r1", "model": "gpt", "usage": {"total_tokens": 3},
                        "choices": [{"finish_reason": "stop", "message": {"content": "Yes"},
                                     "logprobs": {"content": [{"token": "Yes", "logprob": -0.1, "top_logprobs": [
                                         {"token": "Yes", "logprob": -0.1}, {"token": " yes", "logprob": -2.5},
                                         {"token": "No", "logprob": -3.0}]}]}}]}
            http = FakeHttp([response])
            client = ChatCompletions(http, model="gpt", frames_dir=root / "frames",
                                     extra_body={"top_k": 20, "max_tokens": 900, "temperature": 1.0})
            reply = client.complete(conversation(request), request.parameters)
            method, path, body = http.calls[0]
            self.assertEqual((method, path), ("POST", "/chat/completions"))
            self.assertEqual(body["model"], "gpt")
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["max_tokens"], 8)
            self.assertTrue(body["logprobs"])
            self.assertEqual(body["top_logprobs"], 20)
            self.assertEqual(body["top_k"], 20)
            parts = body["messages"][0]["content"]
            self.assertEqual([p["type"] for p in parts], ["image_url", "text"])
            self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(reply.text, "Yes")
            self.assertEqual(reply.scores, {"Yes": -0.1, " yes": -2.5})  # "no" is not a first token here
            self.assertEqual(reply.usage, {"total_tokens": 3})
            self.assertEqual(reply.provenance["response_id"], "r1")
            self.assertEqual(candidate_scores(["a"], [{"token": "a", "logprob": -1.0}]), {"a": -1.0})

    def test_reasoning_is_kept_as_a_think_block_and_system_text_is_plain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = chat_request(root, system="Judge.")
            http = FakeHttp([{"choices": [{"message": {"content": "Score: 1", "reasoning": "because"}}]}])
            client = ChatCompletions(http, model="m", frames_dir=root)
            reply = client.complete(conversation(request), request.parameters)
            self.assertEqual(reply.text, "<think>because</think>\nScore: 1")
            self.assertEqual(http.calls[0][2]["messages"][0], {"role": "system", "content": "Judge."})
            with self.assertRaisesRegex(ValueError, "no logprobs"):
                ChatCompletions(FakeHttp([{"choices": [{"message": {"content": "x"}}]}]), model="m", frames_dir=root
                                ).complete(conversation(request), {"candidates": ["x"]})

    def test_transient_failures_are_retried_and_others_raise(self):
        from worldaakit.api.http import HttpStatusError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = chat_request(root)
            http = FakeHttp([HttpStatusError("POST", 429, "slow down"), {"choices": [{"message": {"content": "ok"}}]}])
            client = ChatCompletions(http, model="m", frames_dir=root, max_retries=1)
            with patch("worldaakit.api.chat.time.sleep"):
                self.assertEqual(client.complete(conversation(request), {}).text, "ok")
            http = FakeHttp([HttpStatusError("POST", 400, "bad")])
            with self.assertRaises(HttpStatusError):
                ChatCompletions(http, model="m", frames_dir=root).complete(conversation(request), {})

    def test_video_frames_are_sampled_evenly_or_sent_whole(self):
        import numpy as np

        try:
            import cv2
        except ImportError:  # pragma: no cover
            self.skipTest("cv2 unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 16))
            for index in range(10):
                writer.write(np.full((16, 32, 3), index * 20, dtype=np.uint8))
            writer.release()
            from worldaakit.api.chat import sample_frames

            frames = sample_frames(video, 4, root / "frames")
            self.assertEqual(len(frames), 4)
            self.assertEqual(sample_frames(video, 4, root / "frames"), frames)  # cached
            request = Request(case_id="judge", endpoint="default", outputs=("text",),
                              inputs={"prompt": Artifact.value("core.text", "p"), "video": Artifact.file("core.video", video)})
            http = FakeHttp([{"choices": [{"message": {"content": "ok"}}]}])
            ChatCompletions(http, model="m", frames_dir=root / "frames", frame_count=4).complete(conversation(request), {})
            parts = http.calls[0][2]["messages"][0]["content"]
            self.assertEqual([p["type"] for p in parts], ["image_url"] * 4 + ["text"])
            http = FakeHttp([{"choices": [{"message": {"content": "ok"}}]}])
            ChatCompletions(http, model="m", frames_dir=root, video_input="video_url").complete(conversation(request), {})
            parts = http.calls[0][2]["messages"][0]["content"]
            self.assertEqual(parts[0]["type"], "video_url")
            self.assertTrue(parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,"))


class OpenAIChatTest(unittest.TestCase):
    def test_model_answers_and_scores_only_when_asked(self):
        from types import SimpleNamespace

        model = OpenAIChat({"model": "gpt-5", "base_url": "http://127.0.0.1:9/v1", "concurrency": 2})
        self.assertEqual(model.spec().endpoints["default"].parameters["additionalProperties"], False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            responses = [{"choices": [{"message": {"content": "A"}, "logprobs": {"content": [
                {"token": "A", "logprob": -0.2, "top_logprobs": [{"token": "A", "logprob": -0.2}]}]}}],
                          "usage": {"prompt_tokens": 10}}] * 3
            with patch("worldaakit.api.openai_chat.HttpClient", lambda *a, **k: FakeHttp(responses)) as _:
                model.start(SimpleNamespace(work_dir=root, run_dir=root))
                scored = model.invoke(chat_request(root, images=1, candidates=["A", "B"], outputs=("text", "scores")))
                self.assertEqual(scored.outputs["text"].data, "A")
                self.assertEqual(scored.outputs["scores"].data, {"A": -0.2})
                self.assertEqual(scored.usage, {"prompt_tokens": 10})
                plain = model.invoke_many([chat_request(root, candidates=["A"]), chat_request(root)])
                self.assertEqual([b.outputs["text"].data for b in plain], ["A", "A"])
                self.assertNotIn("scores", plain[0].outputs)  # not requested
                model.close()
        with self.assertRaisesRegex(ValueError, "required"):
            OpenAIChat({})
        with self.assertRaisesRegex(ValueError, "frame_count"):
            OpenAIChat({"model": "m", "frame_count": 0})


class ChatConversationTest(unittest.TestCase):
    """The CHAT endpoint: a multi-turn conversation with images and tools, kept as written."""

    def test_messages_tools_and_image_bytes_pass_unchanged(self):
        import base64
        from types import SimpleNamespace

        from worldaakit.protocols import CHAT

        model = OpenAIChat({"model": "qwen", "base_url": "http://127.0.0.1:9/v1", "max_retries": 0,
                            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}})
        answer = {"id": "r-1", "model": "qwen", "system_fingerprint": "fp", "usage": {"prompt_tokens": 7},
                  "choices": [{"finish_reason": "tool_calls", "message": {
                      "role": "assistant", "content": None, "reasoning_content": "look first",
                      "tool_calls": [{"id": "call-2", "type": "function",
                                      "function": {"name": "inspect", "arguments": "{\"target\": \"cup\"}"}}]}}]}
        jpeg = b"\xff\xd8\xff fixture jpeg bytes"
        messages = [{"role": "system", "content": "act"},
                    {"role": "user", "content": [{"type": "text", "text": "where?"},
                                                 {"type": "image_url", "image_url": {"url": "image:0", "detail": "high"}}]},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function",
                     "function": {"name": "move", "arguments": "{\"x\": 1}"}}]},
                    {"role": "tool", "tool_call_id": "call-1", "content": "moved"}]
        tools = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.jpg"
            image.write_bytes(jpeg)
            http = FakeHttp([answer])
            with patch("worldaakit.api.openai_chat.HttpClient", lambda *a, **k: http):
                model.start(SimpleNamespace(work_dir=root, run_dir=root))
                request = Request("case", "chat", {"messages": Artifact.value("core.json", messages),
                                                   "images": (Artifact.file("core.image", image),),
                                                   "tools": Artifact.value("core.json", tools)},
                                  ("message", "usage"), parameters={"parallel_tool_calls": False, "max_tokens": 64})
                bundle = model.invoke(request)
        (_, path, body), = http.calls
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(body["messages"][2:], messages[2:])  # tool call ids, arguments and results unchanged
        self.assertEqual(body["messages"][1]["content"][1], {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(), "detail": "high"}})
        self.assertEqual((body["tools"], body["parallel_tool_calls"], body["max_tokens"]), (tools, False, 64))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(bundle.outputs["message"].data, answer["choices"][0]["message"])
        self.assertEqual((bundle.outputs["usage"].data, bundle.usage), ({"prompt_tokens": 7}, {"prompt_tokens": 7}))
        self.assertEqual({key: bundle.provenance[key] for key in ("response_id", "finish_reason", "system_fingerprint")},
                         {"response_id": "r-1", "finish_reason": "tool_calls", "system_fingerprint": "fp"})
        self.assertEqual(model.spec().endpoints["chat"].protocol, CHAT.name)


class ChatModelBatchTest(unittest.TestCase):
    def test_predict_many_threads_only_models_that_declare_concurrency(self):
        import threading
        from types import SimpleNamespace

        from worldaakit.api.chat import Reply
        from worldaakit.benchmarks._shared.chat_judges import ChatJudge

        class Recorder(ChatJudge):
            id = "recorder"
            version = "1"

            def complete(self, messages, parameters, request):
                barrier = getattr(self, "barrier", None)
                if barrier is not None:
                    barrier.wait(timeout=5)  # only concurrent requests get past this together
                return Reply(threading.current_thread().name)

        class Threaded(Recorder):
            id = "threaded"
            concurrency = 2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests = [chat_request(root), chat_request(root)]
            local = Recorder({})
            local.start(SimpleNamespace(work_dir=root, run_dir=root))
            answers = local.predict_many(requests)
            self.assertEqual({bundle.outputs["text"].data for bundle in answers}, {threading.current_thread().name})
            threaded = Threaded({})
            threaded.start(SimpleNamespace(work_dir=root, run_dir=root))
            threaded.barrier = threading.Barrier(2)
            answers = threaded.predict_many(requests)
            self.assertNotIn(threading.current_thread().name, {bundle.outputs["text"].data for bundle in answers})
            with self.assertRaisesRegex(ValueError, "concurrency must be a positive integer"):
                Threaded({"concurrency": 0}).predict_many(requests)


class VllmChatTest(unittest.TestCase):
    def test_phyjudge_checks_video_encoder_in_selected_environment(self):
        for options, expected in (({}, "worldaakit-core"), ({"environment": "my-judge"}, "my-judge")):
            with self.subTest(environment=expected):
                judge = PhyJudge9B({"checkpoint": "/models/base", "lora": "/models/lora", **options})
                requirements = judge.requirements_for_run()
                runtime = requirements[judge.runtime_id]
                self.assertEqual(runtime["env_name"], expected)
                self.assertTrue(any("libx264" in check for check in runtime["python_checks"]))
                self.assertFalse(any("ffmpeg" in item.get("binaries", ()) for item in requirements.values()))

    def test_server_command_lifecycle_and_judge_variants(self):
        from types import SimpleNamespace

        class SampleVllmJudge(VllmChat, ChatJudge):
            id = "sample-vllm-judge"
            default_checkpoint_repo = "Sample/Vllm-Judge"
            options = {"enable_thinking": Option(bool, default=False)}

        self.assertEqual(SampleVllmJudge.option_schema()["checkpoint"].default, "$WORLDAAKIT_MODELS/Sample/Vllm-Judge")
        self.assertEqual(SampleVllmJudge({}).extra_body(), {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(PhyJudge9B({}).extra_body()["top_p"], 0.95)
        self.assertEqual(PhyJudge9B.spec().endpoints["default"].parameters["properties"]["temperature"]["default"], 1.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = SampleVllmJudge({"checkpoint": str(root / "Sample-Vllm"), "tensor_parallel_size": 2,
                                     "gpu_memory_utilization": 0.8, "server_args": ["--trust-remote-code"]})
            (root / "Sample-Vllm").mkdir()
            popen = patch("worldaakit.api.vllm.subprocess.Popen").start()
            self.addCleanup(patch.stopall)
            popen.return_value.poll.return_value = None
            with patch("worldaakit.api.vllm.wait_for_server") as wait:
                model.start(SimpleNamespace(work_dir=root / "work", run_dir=root))
            command = popen.call_args.args[0]
            self.assertIn("vllm.entrypoints.openai.api_server", command)
            self.assertEqual(command[command.index("--served-model-name") + 1], "Sample-Vllm")
            self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "2")
            self.assertEqual(command[command.index("--gpu-memory-utilization") + 1], "0.8")
            self.assertEqual(command[-1], "--trust-remote-code")
            self.assertEqual(wait.call_args.args[1], int(command[command.index("--port") + 1]))
            self.assertEqual(model.client.model, "Sample-Vllm")
            self.assertEqual(model.client.extra_body, {"chat_template_kwargs": {"enable_thinking": False}})
            self.assertNotIn("start_new_session", popen.call_args.kwargs)
            model.close()
            popen.return_value.terminate.assert_called_once()
            # PhyJudge serves the merged weights with the official flags and whole videos.
            judge = PhyJudge9B({"checkpoint": str(root / "base"), "lora": str(root / "lora"), "merged": str(root / "merged")})
            with patch("worldaakit.benchmarks._backends.phyground.merge.ensure_merged_judge", return_value=root / "merged") as merge, \
                    patch("worldaakit.api.vllm.wait_for_server"):
                judge.start(SimpleNamespace(work_dir=root / "work", run_dir=root))
            merge.assert_called_once()
            self.assertEqual(merge.call_args.kwargs, {"revision": PHYJUDGE_REVISION})
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("--model") + 1], str(root / "merged"))
            self.assertEqual(command[command.index("--served-model-name") + 1], "phyjudge")
            self.assertIn("--enforce-eager", command)
            self.assertEqual(command[command.index("--reasoning-parser") + 1], "deepseek_r1")
            self.assertEqual(judge.client.video_input, "video_url")
            self.assertEqual(judge.client.video_max_height, 360)
            judge.close()
            # A server that dies before it is ready is reported and stopped.
            popen.return_value.poll.return_value = 3
            popen.return_value.returncode = 3
            with self.assertRaisesRegex(RuntimeError, "exited with code 3"):
                SampleVllmJudge({"checkpoint": str(root / "Sample-Vllm"), "startup_timeout_seconds": 1}).start(
                    SimpleNamespace(work_dir=root / "work", run_dir=root))


class LocalJudgeTest(unittest.TestCase):
    def test_qwen_scores_first_token_of_each_candidate_at_first_generated_position(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import pytest

        torch = pytest.importorskip("torch")
        judge = Qwen3VL8BInstruct()
        judge.start(SimpleNamespace())
        judge._processor = Mock()
        judge._processor.tokenizer.encode.side_effect = {"yes": [1, 0], "no": [2]}.__getitem__
        judge._processor.batch_decode.return_value = ["yes"]
        first = torch.tensor([[0., 2., -1.]])
        judge._model = Mock(device="cpu")
        judge._model.generate.return_value = SimpleNamespace(
            sequences=torch.tensor([[7, 8, 1, 0]]), scores=(first, -first))
        judge._processor.apply_chat_template.return_value.to.return_value = {"input_ids": torch.tensor([[7, 8]])}

        reply = judge.complete([], {"candidates": ["yes", "no"]}, None)

        self.assertEqual(reply.text, "yes")
        self.assertEqual(reply.scores, dict(zip(("yes", "no"), first.log_softmax(-1)[0, 1:].tolist())))
        self.assertTrue(judge._model.generate.call_args.kwargs["output_scores"])

    def test_qwen3_vl_and_vila_declarations(self):
        self.assertEqual(Qwen3VL8BInstruct.option_schema()["checkpoint"].default, "$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(Qwen3VL8BInstruct.runtime.environment, "worldaakit-core")
        self.assertTrue(Qwen3VL8BInstruct.runtime.shard)
        self.assertEqual(VilaEWM.runtime.environment, "worldaakit-worldmodelbench")
        self.assertEqual(list(VilaEWM.spec().endpoints["default"].outputs), ["text"])
        self.assertEqual(list(Qwen3VL8BInstruct.spec().endpoints["default"].outputs), ["text", "scores"])
        messages = Qwen3VL8BInstruct._messages([{"role": "user", "content": [
            {"type": "image", "path": Path("/a.png")}, {"type": "video", "path": Path("/v.mp4")}, {"type": "text", "text": "q"}]}])
        self.assertEqual(messages, [{"role": "user", "content": [
            {"type": "image", "image": "/a.png"}, {"type": "video", "video": "/v.mp4"}, {"type": "text", "text": "q"}]}])
        with tempfile.TemporaryDirectory() as directory:
            for cls in (Qwen3VL8BInstruct, VilaEWM, PhyJudge9B):
                model = cls({"checkpoint": directory, **({"lora": directory} if cls is PhyJudge9B else {})})
                self.assertEqual(model.execution["predict"].runtime_id, f"runtime-{cls.id}")
                self.assertTrue(model.execution["predict"].shard)

    def test_judges_bind_to_the_benchmarks_that_declare_them(self):
        from worldaakit.benchmarks.phyground import PhyGround
        from worldaakit.benchmarks.worldmodelbench import WorldModelBenchI2V
        from worldaakit.benchmarks.worldolympiad import WorldOlympiad

        for benchmark, judge in ((WorldModelBenchI2V, VilaEWM), (PhyGround, PhyJudge9B),
                                 (WorldOlympiad, Qwen3VLNative)):
            model, operation, outputs, _ = benchmark().scoring_backends["judge"]
            self.assertIs(type(model), judge)
            self.assertTrue(set(outputs) <= model.spec().endpoint(operation).outputs.keys())


if __name__ == "__main__":
    unittest.main()
