from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from worldaakit.api import providers
from worldaakit.api.chat import ChatCompletions
from worldaakit.models.claude import ClaudeFable5p2
from worldaakit.models._shared.chat_api import ExternalChatAPI, NO_THINKING
from worldaakit.models.openai_chat import OpenAIChat
from worldaakit.runner import LocalContext
from worldaakit import Artifact, Request

SCHEMA = {"type": "object", "properties": {"program": {"type": "string"}}, "required": ["program"]}
IMAGE = "data:image/png;base64,iVBORw0KGgo="


def request():
    """A feedback-controller request after the openai dialect's own mapping."""
    return {"model": "m", "messages": [{"role": "system", "content": "Control the robot."},
                                       {"role": "user", "content": [{"type": "text", "text": "Camera: head"},
                                                                    {"type": "image_url", "image_url": {"url": IMAGE}}]}],
            "temperature": 0, "seed": 0, "max_tokens": 8192, "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True},
            "response_format": {"type": "json_schema", "json_schema": {"name": "robot_decision", "strict": True,
                                                                      "schema": SCHEMA}}}


SYSTEM = 'Control the robot.\nReturn one JSON object satisfying the following output schema: ' + json.dumps(
    SCHEMA, separators=(",", ":"))


class ProfileRewriteTest(unittest.TestCase):
    def test_openai_compatible_profiles(self):
        base = {"model": "m", "messages": [{"role": "system", "content": SYSTEM}, request()["messages"][1]],
                "max_tokens": 8192, "reasoning_effort": "high", "stream": False,
                "response_format": {"type": "json_object"}}
        expected = {"deepseek": {**base, "thinking": {"type": "enabled"}},
                    "kimi": {**base, "temperature": 1},
                    "minimax": {**base, "temperature": 1, "thinking": {"type": "adaptive"}}}
        for profile, body in expected.items():
            with self.subTest(profile=profile):
                self.assertEqual(providers.rewrite(profile, request()), body)
        # A request without an output schema keeps its messages and gets no response format.
        plain = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "temperature": 0}
        self.assertEqual(providers.rewrite("kimi", plain), {"model": "m", "messages": plain["messages"],
                                                            "max_tokens": 10, "temperature": 1,
                                                            "reasoning_effort": "high", "stream": False})

    def test_claude_profile_is_a_messages_request(self):
        self.assertEqual(providers.rewrite("claude", request()), {
            "model": "m", "max_tokens": 8192, "stream": True, "system": SYSTEM,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Camera: head"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}]}],
            "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "high"}})
        with self.assertRaisesRegex(ValueError, "request_profile must be one of"):
            providers.rewrite("gemini", request())

    def test_streamed_messages_reply_reads_back_as_a_completion(self):
        events = [{"type": "message_start", "message": {"id": "msg", "type": "message", "model": "m",
                                                        "usage": {"input_tokens": 10}}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "up"}},
                  {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "{}"}},
                  {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
                  {"type": "message_stop"}]
        lines = [line for event in events for line in (f"event: {event['type']}\n".encode(),
                                                       f"data: {json.dumps(event)}\n".encode(), b"\n")]
        reply = providers.completion(providers.read_stream(lines))
        self.assertEqual(reply["choices"], [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "{}", "reasoning_content": "up"}}])
        self.assertEqual(reply["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        with self.assertRaisesRegex(ValueError, "without a complete message"):
            providers.read_stream(lines[:9])


def sse(thinking, text):
    events = [{"type": "message_start", "message": {"id": "msg", "type": "message", "model": "claude-test", "usage": {}}}]
    blocks = ([("thinking", "thinking_delta", "thinking", thinking)] if thinking else []) + [("text", "text_delta", "text", text)]
    for index, (kind, delta, field, value) in enumerate(blocks):
        events += [{"type": "content_block_start", "index": index, "content_block": {"type": kind}},
                   {"type": "content_block_delta", "index": index, "delta": {"type": delta, field: value}}]
    events += [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
               {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class Provider(BaseHTTPRequestHandler):
    """A provider answering /models, /chat/completions and a streamed /messages."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_json({"data": [{"id": self.server.model}]})

    def send_json(self, value):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        decision = json.dumps({"program": "move_eef(left_xyz=[0,0,0.95])", "memory": "raised"})
        reasoning = self.server.reasoning.pop(0)
        if self.path.endswith("/messages"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse(reasoning, decision))
            return
        message = {"content": decision, **({"reasoning_content": reasoning} if reasoning else {})}
        self.send_json({"model": self.server.model, "choices": [{"finish_reason": "stop", "message": message}]})


class ProviderClientTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        self.server.seen, self.server.reasoning = [], []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        environment = patch.dict(os.environ, {"PROVIDER_KEY": "secret", "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        environment.start()
        self.addCleanup(environment.stop)

    def complete(self, model, profile, **api):
        self.server.model = model
        client = ExternalChatAPI(
            self.url,
            model,
            {"api_key_env": "PROVIDER_KEY", "dialect": "openai", "allow_http": True, "request_profile": profile, **api},
            audit_dir=Path(self.tmp.name) / "api-usage",
        )
        body = client.prepare_body({
            "model": model,
            "messages": [
                {"role": "system", "content": "Control the robot."},
                {"role": "user", "content": [{"type": "text", "text": "Move upward for red"}]},
            ],
            "temperature": 0,
            "seed": 0,
            "max_tokens": 4096,
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True},
            "structured_outputs": {"json": SCHEMA},
        })
        reply = client.complete(body)
        return client, reply, body

    def test_native_claude_streams_through_the_shared_http_client(self):
        self.server.reasoning = [None]
        options = {"base_url": self.url, "api_key_env": "PROVIDER_KEY", "stream": True, "record_exchange": True}
        with ClaudeFable5p2(options) as model:
            model.start(LocalContext(self.tmp.name, history_root=self.tmp.name))
            messages = [{"role": "system"}, {"role": "user", "content": "test"}]
            result = model.invoke(Request("one", "chat", {"messages": Artifact.value("core.json", messages)},
                                          ("message",), {"reasoning_effort": "low", "max_tokens": 512}))
        (path, headers, body), = self.server.seen
        self.assertEqual((path, headers["x-api-key"]), ("/v1/messages", "secret"))
        self.assertNotIn("authorization", headers)
        self.assertTrue(body["stream"])
        self.assertEqual(body["output_config"], {"effort": "low"})
        self.assertNotIn("thinking", body)
        self.assertNotIn("system", body)
        self.assertEqual(result.usage, {"completion_tokens": 3})
        self.assertEqual(result.provenance["exchange"]["response"]["stop_reason"], "end_turn")
        self.assertIn("move_eef", result.outputs["message"].data["content"])

    def test_provider_client_sends_the_rewritten_request_and_retries_missing_reasoning(self):
        self.server.reasoning = [None, "red implies upward"]
        client, reply, sent = self.complete("deepseek-test", "deepseek", max_attempts=2)
        self.assertIn("move_eef", reply["choices"][0]["message"]["content"])
        (path, headers, first), (_, _, second) = self.server.seen
        self.assertEqual((path, first, second), ("/v1/chat/completions", sent, sent))
        self.assertEqual((sent["thinking"], sent["reasoning_effort"], sent["response_format"]),
                         ({"type": "enabled"}, "high", {"type": "json_object"}))
        self.assertFalse({"seed", "temperature", "chat_template_kwargs"} & set(sent))
        self.assertEqual(headers["authorization"], "Bearer secret")
        self.assertEqual(client.binding["request_profile"], "deepseek")

    def test_provider_client_calls_claude_through_messages(self):
        self.server.reasoning = ["red implies upward"]
        client, reply, sent = self.complete("claude-test", "claude")
        self.assertIn("move_eef", reply["choices"][0]["message"]["content"])
        path, headers, body = self.server.seen[-1]
        self.assertEqual((path, body, headers["x-api-key"], headers["anthropic-version"]),
                         ("/v1/messages", sent, "secret", "2023-06-01"))
        self.assertNotIn("authorization", headers)
        self.assertEqual(body["thinking"], {"type": "adaptive", "display": "summarized"})
        # A complete reply without thinking is accepted, its reasoning marked.
        self.server.reasoning = [None]
        self.assertEqual(client.answer(sent)["choices"][0]["message"]["reasoning_content"], NO_THINKING)

    def test_openai_chat_rewrites_chat_requests_and_passes_the_profile_to_harnesses(self):
        class Http:
            def json(self, method, path, body):
                self.sent = (path, dict(body))
                return {"model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        chat = ChatCompletions(Http(), model="m", frames_dir=Path(self.tmp.name), request_profile="minimax")
        chat.chat([{"role": "user", "content": "hi"}], [], None, {"temperature": 0, "max_tokens": 9})
        self.assertEqual(chat.http.sent, ("/chat/completions", {
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9, "temperature": 1,
            "reasoning_effort": "high", "stream": False, "thinking": {"type": "adaptive"}}))
        with self.assertRaisesRegex(ValueError, "clients that send their own requests"):
            ChatCompletions(Http(), model="m", frames_dir=Path(self.tmp.name), request_profile="claude").chat(
                [{"role": "user", "content": "hi"}], [], None, {})
        spec = OpenAIChat({"model": "claude-test", "base_url": "https://api.example.com/v1",
                           "api_key_env": "PROVIDER_KEY", "request_profile": "claude"}).service_spec()
        self.assertEqual(spec["request_profile"], "claude")
        with self.assertRaisesRegex(ValueError, "request_profile must be one of"):
            OpenAIChat({"model": "m", "request_profile": "other"})


if __name__ == "__main__":
    unittest.main()
