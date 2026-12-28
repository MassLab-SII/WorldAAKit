"""Every Python block in the integration guides executes, and the adapters it defines plan
against a built-in counterpart of the same protocol."""
from __future__ import annotations

import re

from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit._engine.planner import Planner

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


def test_guide_examples_execute_and_pair_with_builtin_adapters(repo_root, registry):
    planner = Planner()
    models = [registry.model(name).spec() for name in registry.model_ids()]
    benchmarks = [registry.benchmark(name).spec() for name in registry.benchmark_ids()]
    model_protocols = {e.protocol for model in models for e in model.endpoints.values()}
    benchmark_protocols = {bench.protocol for bench in benchmarks}
    seen = 0
    for guide in GUIDES:
        text = (repo_root / guide).read_text(encoding="utf-8")
        for block in BLOCK.findall(text):
            for cls in adapters(block):
                spec = cls.spec()
                seen += 1
                if issubclass(cls, ModelAdapter):
                    if not benchmark_protocols.intersection(e.protocol for e in spec.endpoints.values()):
                        continue
                    pairs = ((spec, bench) for bench in benchmarks)
                else:
                    if spec.protocol not in model_protocols:
                        continue
                    pairs = ((model, spec) for model in models)
                assert any(planner.plan(*pair).status != "not_applicable" for pair in pairs), (guide, cls.id)
    assert seen >= 6
