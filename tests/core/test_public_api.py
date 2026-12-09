"""The names an integrator imports from ``worldaakit``. Change deliberately."""
from __future__ import annotations

import unittest

import worldaakit

PUBLIC = {
    "Artifact",
    "ArtifactBundle",
    "AsyncModelAdapter",
    "BenchmarkAdapter",
    "Case",
    "Deferred",
    "Endpoint",
    "EvaluationResult",
    "EvaluationRunner",
    "Excluded",
    "Model",
    "ModelAdapter",
    "Operation",
    "Option",
    "Port",
    "Request",
    "Protocol",
    "RunContext",
    "Runtime",
}


class PublicApiTest(unittest.TestCase):
    def test_public_names(self):
        self.assertEqual(set(worldaakit.__all__), PUBLIC)
        for name in PUBLIC:
            getattr(worldaakit, name)


if __name__ == "__main__":
    unittest.main()
