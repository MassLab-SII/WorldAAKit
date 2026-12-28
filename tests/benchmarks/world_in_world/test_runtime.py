"""Native runtime and device placement for World-in-World tasks."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from worldaakit.benchmarks.world_in_world import (
    CosmosWorldInWorldManipulation,
    WorldInWorldIGNav,
    WorldInWorldManipulation,
)
from worldaakit.benchmarks.world_in_world_aeqa import WorldInWorldAEQA
from worldaakit.benchmarks.world_in_world_ar import WorldInWorldAR
from worldaakit.runtime import compile_runtime

from .support import RUNTIME

HABITAT_TASKS = (
    (WorldInWorldAR, {"sam2_host": "sam:6001"}),
    (WorldInWorldIGNav, {}),
    (WorldInWorldAEQA, {"grounding_sam2_host": "sam:6002"}),
)

ALL_TASKS = (*HABITAT_TASKS, (WorldInWorldManipulation, {"eval_sets": ["push_buttons"]}))


class RuntimeTest(unittest.TestCase):
    def test_official_environments_do_not_run_adapter_workers(self):
        for cls in (WorldInWorldAR, WorldInWorldIGNav, WorldInWorldAEQA, WorldInWorldManipulation):
            with self.subTest(benchmark=cls.id):
                options = {"environment": "/envs/wiw39/bin/python", "data": "/data/wiw"}
                if cls is WorldInWorldManipulation:
                    options["eval_sets"] = ["push_buttons"]
                benchmark = cls(options)
                self.assertFalse(benchmark.execution)
                requirement = benchmark.requirements_for_run()[benchmark.runtime_id]
                self.assertEqual(requirement["python"], "/envs/wiw39/bin/python")
                self.assertEqual(requirement["imports"], list(benchmark.runtime.imports))
                self.assertEqual(requirement["python_checks"], [])

    def test_official_processes_keep_the_selected_gpu(self):
        for options, expected in (({}, "0"), ({"gpu": 3}, "3"), ({"gpu": 3, "gpus": [1, 2]}, "1,2")):
            for cls in (WorldInWorldAR, WorldInWorldManipulation):
                with self.subTest(benchmark=cls.id, options=options):
                    benchmark = cls({**options, "eval_sets": ["push_buttons"]} if cls is WorldInWorldManipulation
                                    else options)
                    self.assertEqual(benchmark.environment(Path("/ws"))["CUDA_VISIBLE_DEVICES"], expected)

    def test_official_environment_does_not_require_worldaakit_worker_for_any_task(self):
        for benchmark_type, task_options in ALL_TASKS:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/tmp/wiw-data",
                                            "environment": "legacy-world-in-world"})
                compiled = compile_runtime(benchmark)
                official = compiled.requirements[benchmark.runtime_id]
                self.assertEqual(official["kind"], "conda")
                self.assertEqual(official["env_name"], "legacy-world-in-world")
                self.assertTrue(any("import " in check for check in official["python_checks"]))
                self.assertNotIn("worldaakit._engine.worker",
                                 "\n".join(official.get("python_checks", [])))

    def test_habitat_solver_runtime_exposes_the_existing_habitat_lab_checkout(self):
        habitat_root = "/repro/src/habitat-lab"
        for benchmark_type, task_options in HABITAT_TASKS:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/repro/data",
                                            "habitat_source_root": habitat_root})
                paths = benchmark.environment(Path("/run/backend/world-in-world"))["PYTHONPATH"].split(os.pathsep)
                self.assertIn("/run/backend/world-in-world", paths)
                self.assertIn(f"{habitat_root}/habitat-lab", paths)
                self.assertIn(f"{habitat_root}/habitat-baselines", paths)

                requirement = compile_runtime(benchmark).requirements[benchmark.runtime_id]
                self.assertIn(f"{habitat_root}/habitat-lab", requirement["environment"]["PYTHONPATH"])
                self.assertIn(f"{habitat_root}/habitat-baselines", requirement["environment"]["PYTHONPATH"])
                self.assertIn("habitat", requirement["imports"])
                self.assertIn("habitat_baselines", requirement["imports"])

    def test_all_native_world_in_world_runtimes_expose_open_eqa_for_shared_evaluator(self):
        for benchmark_type, task_options in ALL_TASKS:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/repro/data",
                                            **({"manip_data": "/repro/rlbench"}
                                               if benchmark_type is WorldInWorldManipulation else {})})
                paths = benchmark.environment(Path("/run/backend/world-in-world"))["PYTHONPATH"].split(os.pathsep)
                self.assertIn("/run/backend/world-in-world/subtrees/open-eqa", paths)

    def test_manipulation_runtime_checks_vendored_pyrep_and_simulator_library_path(self):
        simulator = "/sim/CoppeliaSim"
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/native/libs"}):
            benchmark = WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"],
                                                  "data": "/data/world-in-world",
                                                  "manip_data": "/data/rlbench",
                                                  "simulator_root": simulator,
                                                  "environment": "wiw-repro-manip"})
            compiled = compile_runtime(benchmark)
            requirement = compiled.requirements[benchmark.runtime_id]
            environment = requirement["environment"]
            self.assertIn("/downstream/world-in-world-manip/wiw_manip/envs/PyRep",
                          environment["PYTHONPATH"])
            self.assertIn("/downstream/world-in-world-manip/wiw_manip/envs",
                          environment["PYTHONPATH"])
            self.assertEqual(environment["LD_LIBRARY_PATH"], simulator + os.pathsep + "/existing/native/libs")
            checks = "\n".join(requirement["python_checks"])
            self.assertIn("import hydra, omegaconf, pyrep, amsolver, gymnasium", checks)
            self.assertNotIn("import rlbench", checks)
            command_environment = benchmark.environment(Path("/tmp/wiw-work"))
            self.assertIn(
                "/tmp/wiw-work/downstream/world-in-world-manip/wiw_manip/envs/PyRep",
                command_environment["PYTHONPATH"].split(os.pathsep),
            )
            self.assertIn(
                "/tmp/wiw-work/downstream/world-in-world-manip/wiw_manip/envs",
                command_environment["PYTHONPATH"].split(os.pathsep),
            )
            self.assertEqual(command_environment["LD_LIBRARY_PATH"],
                             simulator + os.pathsep + "/existing/native/libs")

    def test_native_solver_commands_use_the_benchmark_runtime(self):
        configurations = (
            (WorldInWorldAR, {"sam2_host": "sam2:6001"}),
            (WorldInWorldIGNav, {}),
            (WorldInWorldAEQA, {"grounding_sam2_host": "grounding:6002"}),
            (WorldInWorldManipulation, {
                "eval_sets": ["push_buttons"],
                "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            }),
            (CosmosWorldInWorldManipulation, {
                "eval_sets": ["push_buttons"],
                "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            }),
        )
        for benchmark_type, task_options in configurations:
            with self.subTest(benchmark=benchmark_type.id):
                options = {**RUNTIME, **task_options, "data": "/tmp/wiw-data",
                           "environment": "legacy-world-in-world"}
                if "eval_sets" in task_options:
                    options["manip_data"] = "/tmp/wiw-manip-data"
                benchmark = benchmark_type(options)
                case = next(benchmark.cases(None))
                calls = []
                context = SimpleNamespace(command=lambda *args, **kwargs: calls.append((args, kwargs)))
                benchmark.run_solver(case, "smoke", Path("/tmp/wiw-work"), "127.0.0.1:4567", context)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["runtime"], benchmark.runtime_id)
                self.assertEqual(calls[0][1].get("python", False),
                                 benchmark_type is not WorldInWorldManipulation)

    def test_ignav_official_scope_matches_released_episode_manifest(self):
        benchmark = WorldInWorldIGNav({**RUNTIME})
        case = next(benchmark.cases(None))
        self.assertEqual(benchmark.official_episodes, 144)
        self.assertEqual(case.metadata["official_episodes"], 144)
