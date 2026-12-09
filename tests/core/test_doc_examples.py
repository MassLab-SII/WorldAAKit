"""Every Python block in the integration guides executes, and the adapters it defines plan
against a built-in counterpart of the same protocol."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.registry import Registry
from worldaakit._engine.planner import Planner

ROOT = Path(__file__).resolve().parents[2]
GUIDES = (
    "docs/en/adding-a-model.md",
    "docs/en/adding-a-benchmark.md",
    "docs/zh/adding-a-model.md",
    "docs/zh/adding-a-benchmark.md",
    "README.md",
    "README_zh-CN.md",
)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def adapters(source: str):
    namespace = {"__name__": "doc_example"}
    exec(compile(source, "<doc>", "exec"), namespace)
    return [value for value in namespace.values()
            if isinstance(value, type) and issubclass(value, (ModelAdapter, BenchmarkAdapter))
            and value.__module__ == "doc_example" and value.__dict__.get("id")]


class DocExampleTest(unittest.TestCase):
    def test_guide_examples_execute_and_pair_with_builtin_adapters(self):
        registry = Registry.discover(strict=True)
        planner = Planner()
        seen = 0
        for guide in GUIDES:
            text = (ROOT / guide).read_text(encoding="utf-8")
            for block in BLOCK.findall(text):
                with self.subTest(guide=guide, block=block.strip().splitlines()[0]):
                    for cls in adapters(block):
                        spec = cls.spec()
                        if issubclass(cls, ModelAdapter):
                            partners = [registry.benchmark(item).spec() for item in registry.benchmark_ids()]
                            matches = [p for p in partners if planner.plan(spec, p).status != "not_applicable"]
                        else:
                            partners = [registry.model(item).spec() for item in registry.model_ids()]
                            matches = [m for m in partners if planner.plan(m, spec).status != "not_applicable"]
                        protocols = {endpoint.protocol for endpoint in spec.endpoints.values()} \
                            if issubclass(cls, ModelAdapter) else {spec.protocol}
                        builtin = {p.protocol for p in partners} if issubclass(cls, ModelAdapter) \
                            else {e.protocol for m in partners for e in m.endpoints.values()}
                        if protocols & builtin:  # a shared protocol: at least one built-in partner pairs
                            self.assertTrue(matches, f"{cls.id} pairs with no built-in adapter")
                        seen += 1
        self.assertGreaterEqual(seen, 6)


if __name__ == "__main__":
    unittest.main()
