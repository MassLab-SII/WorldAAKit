"""World-in-World catalog entries, examples and dependency-free discovery."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import pytest
from registry_fixture import builtin_registry
from repo_paths import EXAMPLES, SRC

from worldaakit._engine.planner import Planner
from worldaakit.suite import load_suite


def example_env(output_root):
    return {
        "WIW_COSMOS_CHECKPOINT": "/models/Cosmos3-Super-Image2Video",
        "WIW_COSMOS_REPO": "/src/cosmos-framework",
        "WIW_COSMOS_ENV": "worldaakit-cosmos3",
        "WIW_COSMOS_WAN_VAE": "/models/Wan-VAE",
        "WIW_COSMOS_AVAE_DIR": "/models/Cosmos-AudioTokenizer",
        "WIW_MODEL_GPUS": "1",
        "WIW_SIM_GPU": "0",
        "WIW_DATA_ROOT": "/data/world-in-world",
        "WIW_HABITAT_SOURCE_ROOT": "/src/world-in-world-repro/src/habitat-lab",
        "WIW_HABITAT_ENV": "worldaakit-world-in-world",
        "WIW_MANIP_ENV": "worldaakit-world-in-world-manip",
        "WIW_MANIP_DATA_ROOT": "/data/world-in-world-manip",
        "WIW_COPPELIASIM_ROOT": "/opt/CoppeliaSim",
        "WIW_VLLM_HOST": "planner:8000",
        "WIW_SAM2_HOST": "sam:6001",
        "WIW_GROUNDING_SAM2_HOST": "grounding:6002",
        "WIW_JUDGE_HOST": "judge:8000",
        "WIW_OUTPUT_ROOT": str(output_root),
    }


class ExampleTest(unittest.TestCase):
    def test_each_benchmark_example_plans_with_a_real_i2v_model(self):
        examples = EXAMPLES / "world-in-world"
        variables = example_env("/tmp/worldaakit-examples")
        with patch.dict(os.environ, variables):
            registry = builtin_registry()
            planner = Planner()
            for short_name in ("ar", "ignav", "aeqa", "manipulation"):
                with self.subTest(benchmark=short_name):
                    config = load_suite(examples / f"{short_name}.yaml")
                    self.assertEqual(len(config.runs), 1)
                    pair = config.runs[0]
                    self.assertEqual(pair.model.id, "cosmos3-super-image2video")
                    self.assertEqual(pair.model.endpoint, "i2v")
                    self.assertEqual(pair.model.options["checkpoint"], variables["WIW_COSMOS_CHECKPOINT"])
                    self.assertEqual(pair.model.parameters["frames"], 81)
                    self.assertEqual(pair.model.parameters["fps"], 24)
                    self.assertEqual(pair.model.parameters["steps"], 10)
                    self.assertEqual(pair.benchmark.id, f"cosmos-world-in-world-{short_name}")
                    self.assertEqual(pair.benchmark.options["data"], variables["WIW_DATA_ROOT"])
                    if short_name == "manipulation":
                        self.assertEqual(pair.benchmark.options["manip_data"],
                                         variables["WIW_MANIP_DATA_ROOT"])
                        self.assertEqual(pair.benchmark.options["environment"],
                                         variables["WIW_MANIP_ENV"])
                        self.assertEqual(pair.benchmark.options["selected_episodes"], {
                            "push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]})
                    decision = planner.plan(registry.model(pair.model.id).spec(),
                                            registry.benchmark(pair.benchmark.id).spec())
                    self.assertNotEqual(decision.status, "not_applicable")

    @pytest.mark.slow
    def test_example_runner_plans_each_task_without_starting_a_model(self):
        examples = EXAMPLES / "world-in-world"
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                **os.environ,
                "WORLDAAKIT_PYTHON": sys.executable,
                "PYTHONPATH": str(SRC),
                **example_env(directory),
            }
            for short_name in ("ar", "ignav", "aeqa", "manipulation"):
                with self.subTest(benchmark=short_name):
                    process = subprocess.run(["bash", str(examples / "run.sh"), short_name, "plan"],
                                             cwd=examples.parents[1], env=environment, text=True,
                                             capture_output=True, timeout=30)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    plan = json.loads(process.stdout)
                    self.assertEqual(plan["cells"][0]["benchmark"],
                                     f"cosmos-world-in-world-{short_name}")
                    self.assertNotEqual(plan["cells"][0]["status"], "not_applicable")

    def test_catalog_binds_image_to_video_models_and_needs_no_model_shim(self):
        registry = builtin_registry()
        benchmarks = [item for item in registry.benchmark_ids() if item.startswith("world-in-world")]
        self.assertEqual(benchmarks, ["world-in-world-aeqa", "world-in-world-ar", "world-in-world-ignav",
                                      "world-in-world-manipulation"])
        self.assertFalse([item for item in registry.model_ids() if item.startswith("world-in-world")])
        planner = Planner()
        for benchmark in benchmarks:
            spec = registry.benchmark(benchmark).spec()
            decision = planner.plan(registry.model("wan2.2-ti2v-5b").spec(), spec)
            self.assertNotEqual(decision.status, "not_applicable", benchmark)
            self.assertEqual(decision.binding.endpoint, "i2v")
            self.assertEqual(planner.plan(registry.model("mock").spec(), spec).status, "not_applicable")


BLOCKED_DISCOVERY = textwrap.dedent(
    """
    import importlib.abc
    import sys

    class _BlockNumpy(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("numpy is blocked by WorldInWorldDiscoveryTest")
            return None

    sys.meta_path.insert(0, _BlockNumpy())

    from worldaakit.registry import Registry

    ids = set(Registry.discover(strict=True).benchmark_ids())
    expected = {
        "world-in-world-ar",
        "world-in-world-ignav",
        "world-in-world-aeqa",
        "world-in-world-manipulation",
        "matrix-world-in-world-ar",
        "matrix-world-in-world-manipulation",
        "wan-world-in-world-ar",
        "wan-world-in-world-manipulation",
    }
    missing = expected - ids
    assert not missing, f"benchmarks lost without numpy: {sorted(missing)}"
    print("ok")
    """
)


class WorldInWorldDiscoveryTest(unittest.TestCase):
    """World-in-World benchmark discovery must not require optional numerical runtimes."""

    def test_t1_entries_own_their_services(self):
        registry = builtin_registry()
        ar = registry.benchmark("world-in-world-ar")
        aeqa = registry.benchmark("world-in-world-aeqa")
        self.assertEqual(ar.__module__.split(".")[-1], "world_in_world_ar")
        self.assertEqual(aeqa.__module__.split(".")[-1], "world_in_world_aeqa")
        self.assertIn("sam2_host", ar.option_schema())
        self.assertNotIn("evaluator_host", ar.option_schema())
        self.assertIn("grounding_sam2_host", aeqa.option_schema())
        self.assertNotIn("sam2_host", aeqa.option_schema())

    @pytest.mark.slow
    def test_world_in_world_benchmarks_discover_without_numpy_installed(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(SRC), env.get("PYTHONPATH")])
        )
        completed = subprocess.run(
            [sys.executable, "-c", BLOCKED_DISCOVERY],
            capture_output=True, text=True, env=env, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertIn("ok", completed.stdout)
