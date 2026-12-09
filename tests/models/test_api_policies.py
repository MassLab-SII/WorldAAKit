"""Registry and chat-feedback route checks for unified LIBERO and pure chat models."""
import unittest

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.libero import Libero, LiberoFeedback
from worldaakit.registry import Registry


class CurrentApiPoliciesTests(unittest.TestCase):
    def test_registry_exposes_unified_libero_and_pure_chat_models_without_retired_entries(self):
        registry = Registry.discover(strict=True)
        self.assertIn("libero", registry.benchmark_ids())
        self.assertIn("hf-chat", registry.model_ids())
        self.assertIn("openai-chat", registry.model_ids())
        self.assertTrue(set(registry.benchmark_ids()).isdisjoint({
            "libero-openpi", "libero-openwam", "libero-cosmos3", "libero-cosmos3-edge",
            "libero10-cosmos3-edge", "libero-feedback", "libero-cap", "robodojo-xpolicylab",
        }))
        self.assertTrue(set(registry.model_ids()).isdisjoint({
            "qwen38-27b-feedback-libero", "qwen38-27b-cap-libero", "qwen38-27b-cap-robotwin",
            "qwen38-27b-cap-robodojo", "qwen38-27b-feedback-robodojo", "qwen38-27b-roboprobe-robodojo",
        }))

    def test_chat_models_bind_directly_to_libero_feedback_route(self):
        registry = Registry.discover(strict=True)
        for model_id in ("hf-chat", "openai-chat"):
            binding = bind(registry.model(model_id).spec(), Libero.spec())
            self.assertEqual(binding.protocol, "chat")
            self.assertIs(Libero.implementation_for(binding.protocol), LiberoFeedback)


if __name__ == "__main__":
    unittest.main()
