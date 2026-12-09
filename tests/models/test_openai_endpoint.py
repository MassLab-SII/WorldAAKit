"""openai-chat's two endpoints: VISION_CHAT requests (unchanged) and the OPENAI_ENDPOINT service an
agent harness calls by URL."""
import unittest

from worldaakit import BenchmarkAdapter
from worldaakit._engine.planner import bind
from worldaakit.contracts import BenchmarkSpec
from worldaakit.interaction import SERVICE_KEYS
from worldaakit.models.openai_chat import OpenAIChat


class OpenAIEndpointTest(unittest.TestCase):
    def spec(self, **options):
        return OpenAIChat({"model": "served", **options}).service_spec()

    def test_vision_chat_endpoint_and_its_cache_identity_are_unchanged(self):
        endpoints = OpenAIChat.spec().endpoints
        from worldaakit.protocols import CHAT, SERVICE_OPENAI_CHAT_COMPLETIONS
        self.assertEqual(set(endpoints), {"chat", "policy"})
        self.assertEqual(endpoints["policy"].protocol, SERVICE_OPENAI_CHAT_COMPLETIONS.name)
        self.assertEqual(endpoints["policy"].kind, "service")
        chat = BenchmarkSpec(id="chat", name="chat", protocol=CHAT.name,
                             inputs=CHAT.inputs, outputs=CHAT.outputs)
        self.assertEqual(bind(OpenAIChat.spec(), chat).endpoint, "chat")
        class ServiceBenchmark(BenchmarkAdapter):
            id = "service"
            protocol = SERVICE_OPENAI_CHAT_COMPLETIONS

        self.assertEqual(bind(OpenAIChat.spec(), ServiceBenchmark.spec()).endpoint, "policy")

    def test_service_spec_names_endpoint_model_and_credential_variable(self):
        spec = self.spec(base_url="https://api.example.test/v1")
        self.assertEqual(spec, {"endpoint": "https://api.example.test/v1", "served_model": "served",
                                "api_key_env": "OPENAI_API_KEY"})
        self.assertLessEqual(set(spec), SERVICE_KEYS)
        self.assertEqual(self.spec(base_url="https://api.example.test/v1", api_key_env="MY_KEY")["api_key_env"],
                         "MY_KEY")
        # A loopback server needs no key unless one is named; an explicit null means keyless.
        self.assertEqual(self.spec(base_url="http://127.0.0.1:8000/v1"),
                         {"endpoint": "http://127.0.0.1:8000/v1", "served_model": "served"})
        self.assertNotIn("api_key_env", self.spec(api_key_env=None))

    def test_service_spec_rejects_settings_the_harness_would_ignore_or_leak(self):
        with self.assertRaisesRegex(ValueError, "extra_body"):
            self.spec(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            self.spec(base_url="http://gpu-box:8000/v1")
        self.assertEqual(self.spec(base_url="http://gpu-box:8000/v1", allow_http=True)["endpoint"],
                         "http://gpu-box:8000/v1")
        with self.assertRaises(ValueError):
            self.spec(base_url="https://user:secret@api.example.test/v1")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            OpenAIChat({"model": " "}).service_spec()


if __name__ == "__main__":
    unittest.main()
