"""Plugins are independent: deleting one leaves every other model and benchmark discoverable and runnable.

Each case copies the installed package, deletes one plugin (its entry modules and the backend
only it uses) and, in a fresh interpreter, discovers the rest strictly and runs mock x mock.
The static rules behind this (entries never import each other, backends import no other
plugin) are in ``test_layering``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from repo_paths import PACKAGE

# One plugin of each shape: a model family with a backend, a model on shared bases, a benchmark
# family sharing one backend, and a benchmark with vendored official code.
PLUGINS = {
    "pi05": ["models/pi05.py", "models/_backends/pi05"],
    "openai-chat": ["models/openai_chat.py"],
    "libero": ["benchmarks/libero.py", "benchmarks/_backends/libero"],
    "vbench2": ["benchmarks/vbench2.py", "benchmarks/_backends/vbench2"],
    "world-in-world": ["benchmarks/world_in_world.py", "benchmarks/world_in_world_ar.py",
                       "benchmarks/world_in_world_aeqa.py", "benchmarks/_backends/world_in_world"],
    "world-in-world-ar": ["benchmarks/world_in_world_ar.py"],
    "world-in-world-aeqa": ["benchmarks/world_in_world_aeqa.py"],
    **{name: [f"benchmarks/{name}.py", f"benchmarks/_backends/{name}"] for name in (
        "clevrer", "cv_bench", "embspatial_bench", "mmsi_bench", "physbench", "pio",
        "video_mme_v2", "vlabench_static", "vsi_bench",
    )},
}

PROBE = """
import json, sys, tempfile
from pathlib import Path
from worldaakit.registry import Registry
from worldaakit.suite import SuiteRunner, load_suite
registry = Registry.discover(strict=True)
scratch = tempfile.TemporaryDirectory()
root = Path(scratch.name)
(root / "samples.json").write_text(json.dumps([{"id": "a", "prompt": "hi", "answer": "hi"}]))
(root / "suite.yaml").write_text("name: probe\\noutput_dir: results\\nmodels: [mock]\\n"
                                 "benchmarks:\\n  - id: mock\\n    options:\\n      dataset: ./samples.json\\n")
result = SuiteRunner(load_suite(root / "suite.yaml"), registry).run()
print(json.dumps({"models": {i: registry.source("model", i) for i in registry.model_ids()},
                  "benchmarks": {i: registry.source("benchmark", i) for i in registry.benchmark_ids()},
                  "ran": result["success"]}))
"""


def survey(root: Path) -> dict:
    environment = {**os.environ, "PYTHONPATH": str(root)}
    output = subprocess.run([sys.executable, "-c", PROBE], env=environment, cwd=root, capture_output=True,
                            text=True, timeout=300)
    if output.returncode:
        raise AssertionError(output.stderr[-3000:])
    return json.loads(output.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def full_catalog():
    return survey(PACKAGE.parent)


@pytest.mark.slow
@pytest.mark.parametrize("plugin", tuple(PLUGINS))
def test_deleting_any_plugin_leaves_the_others_running(plugin, full_catalog):
    paths = PLUGINS[plugin]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        package = root / "worldaakit"
        shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns("__pycache__"))
        for path in paths:
            target = package / path
            assert target.exists(), path
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        rest = survey(root)

    assert rest["ran"]
    removed = {"module:worldaakit." + path[:-3].replace("/", ".")
               for path in paths if path.endswith(".py")}
    discovered = set(full_catalog["models"].values()) | set(full_catalog["benchmarks"].values())
    assert removed <= discovered
    for side in ("models", "benchmarks"):
        expected = {name: source for name, source in full_catalog[side].items() if source not in removed}
        assert rest[side] == expected
