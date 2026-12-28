from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from worldaakit._engine.planner import Planner
from worldaakit.adapter import ModelAdapter
from worldaakit.benchmarks._backends.robodojo.results import (
    aggregate_robodojo,
    parse_robodojo_result,
)
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.audit import audited_entry
from worldaakit.options import Option
from worldaakit.protocols import ROBOT_ROBODOJO_EEF
from worldaakit.registry import Registry, default_registry
from worldaakit.runner import EvaluationRunner
from worldaakit.runtime import Runtime


def dojo_result():
    return {
        "eval_time": 2,
        "score": 50.0,
        "success_rate": 0.5,
        "details": {
            "0": {"layout_id": 0, "score": 1.0, "success": True},
            "1": {"layout_id": 1, "score": 0.0, "success": False},
        },
    }


class FixturePolicy(ModelAdapter):
    """A policy answering RoboDojo's end-effector track from the instruction and slot alone."""

    id = "fixture-native-policy"
    runtime = None
    endpoints = {"policy": ROBOT_ROBODOJO_EEF}

    def reset(self, session_id):
        pass

    def runtime_for_run(self):
        return None

    def predict(self, request):
        chunks = [[{**{f"{s}_ee_pose": [0.0] * 7 for s in ("left", "right")},
                   **{f"{s}_ee_joint_state": [0.0] for s in ("left", "right")}}] for _ in request.inputs["env_idx"].data]
        return ArtifactBundle(case_id=request.case_id, request_id=request.id,
                              outputs={"ee_actions": Artifact.value("core.action", chunks)})


class FixtureBenchmark(RoboDojo):
    id = "fixture-native-benchmark"
    options = {"fixture": Option()}
    runtime = Runtime(assets=("{fixture}",))
    calls = 0

    def materialize(self, context):
        return self.path("fixture").parent

    def execute_task(
        self, case, service, workspace, attempt_dir, context, timeout_seconds
    ):
        from worldaakit.harness.audit import audited_entry

        type(self).calls += 1
        output = attempt_dir / "result.json"
        args = [
            str(workspace / "simulate.py"),
            str(self.path("fixture")),
            str(output),
            service["url"],
        ]
        context.command(
            audited_entry(args, attempt_dir / "simulator_imports.json"),
            python=True,
            name="fixture-simulator",
            cwd=workspace,
            timeout_seconds=timeout_seconds,
        )
        return output


class NativeResultFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "result.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, value):
        self.path.write_text(json.dumps(value))
        return self.path


class NativeResultTests(NativeResultFixture):
    def parse_dojo(self, value):
        return parse_robodojo_result(
            self.write(value),
            task="stack_bowls",
            expected=2,
            dimension="generalization",
            seed=0,
        )

    def test_frozen_scope_and_denominators(self):
        dojo = RoboDojo().task_definitions()
        self.assertEqual(len(dojo), 54)
        self.assertEqual(sum(x["episodes"] for x in dojo.values()), 2100)

    def test_registry_and_incompatible_models(self):
        registry = default_registry()
        self.assertFalse(registry.issues)
        for model, benchmark, compatible in [
            ("openwam-alpha-robodojo", "robodojo", True),
            ("pi05", "robodojo", True),
            ("openwam-alpha-libero", "robodojo", False),
            ("wan2.2-ti2v-5b", "robodojo", False),
        ]:
            plan = Planner().plan(
                registry.model(model).spec(), registry.benchmark(benchmark).spec()
            )
            self.assertEqual(plan.status != "not_applicable", compatible)

    def test_dojo_preserves_failure_and_score_units(self):
        rows = self.parse_dojo(dojo_result())
        metrics, _ = aggregate_robodojo(rows)
        self.assertEqual(metrics["generalization.score"], 50)
        self.assertEqual(metrics["episode_success_rate"], 0.5)
        self.assertNotIn("avg_score", metrics)
        self.assertIsNone(rows[0]["episode_length"])

    def test_dojo_rejects_incomplete_and_duplicate_layouts(self):
        value = dojo_result()
        value["eval_time"] = 1
        with self.assertRaises(ValueError):
            self.parse_dojo(value)
        value = dojo_result()
        value["details"]["1"]["layout_id"] = 0
        with self.assertRaises(ValueError):
            self.parse_dojo(value)

    def test_dojo_rejects_bad_aggregates_and_string_booleans(self):
        value = dojo_result()
        value["success_rate"] = 100
        with self.assertRaises(ValueError):
            self.parse_dojo(value)
        value = dojo_result()
        value["details"]["1"]["success"] = "false"
        with self.assertRaises(ValueError):
            self.parse_dojo(value)

    def test_five_dimensions_are_not_episode_weighted(self):
        dimensions = ["generalization", "memory", "precision", "long-horizon", "open"]
        rows = [
            {
                "episode_id": str(i),
                "dimension": d,
                "episode_return": float(i == 0),
                "success": i == 0,
            }
            for i, d in enumerate(dimensions)
        ]
        rows.append({**rows[0], "episode_id": "extra"})
        metrics, _ = aggregate_robodojo(rows)
        self.assertEqual(metrics["avg_score"], 20)
        self.assertEqual(metrics["avg_success_rate"], 0.2)
        self.assertAlmostEqual(metrics["episode_success_rate"], 1 / 3)

    def test_native_parallel_completion_may_have_gaps_in_ids(self):
        value = dojo_result()
        value["details"]["1"]["layout_id"] = 3
        self.assertEqual(len(self.parse_dojo(value)), 2)


@pytest.mark.slow
class NativeStageTests(NativeResultFixture):
    def setUp(self):
        super().setUp()
        # The simulator asks the lane's policy once through the channel, then writes the result.
        (self.root / "simulate.py").write_text(
            "import shutil,sys\nfrom worldaakit.api.channel import connect\n"
            "with connect(sys.argv[3]) as policy:\n"
            " import numpy as np\n"
            " images = {c: [np.zeros((2,2,3), dtype=np.uint8)] for c in ('cam_head','cam_left_wrist','cam_right_wrist')}\n"
            " state = {f'{s}_{k}': [0.] * n for s in ('left','right') for k,n in "
            "(('arm_joint_state',6),('ee_joint_state',1),('ee_pose',7))}\n"
            " assert policy.invoke({**images, 'state': [state], 'instruction': ['stack'], 'env_idx': [0]})['ee_actions']\n"
            "shutil.copyfile(sys.argv[1],sys.argv[2])\n"
        )

    def make_runner(self, output="outputs", tasks=None):
        registry = Registry()
        registry.register_model(FixturePolicy, source="fixture")
        registry.register_benchmark(FixtureBenchmark, source="fixture")
        return EvaluationRunner(model=FixturePolicy.id, benchmark=FixtureBenchmark.id,
            output_dir=self.root / output, registry=registry,
            benchmark_options={"fixture": str(self.path), "tasks": tasks or ["stack_bowls"], "episodes": 2})

    def test_task_granularity_and_fresh_output_isolation(self):
        self.write(dojo_result())
        run = self.make_runner(tasks=["stack_bowls", "stack_bowls_random"])
        self.assertTrue(run.setup()["ready"])
        first = run.run()
        self.assertTrue(first["success"])
        before = FixtureBenchmark.calls
        self.assertEqual(len(list(run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json"))), 2)
        old_ids = {p.parent.name for p in run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json")}
        second = run.run()
        self.assertTrue(second["success"])
        self.assertEqual(FixtureBenchmark.calls, before)
        fresh = self.make_runner(output="fresh", tasks=["stack_bowls", "stack_bowls_random"])
        self.assertTrue(fresh.setup()["ready"])
        self.assertTrue(fresh.run()["success"])
        self.assertEqual(FixtureBenchmark.calls, before + 2)
        new_ids = {p.parent.name for p in fresh.run_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json")}
        self.assertFalse(old_ids & new_ids)

    def test_simulator_failure_stops_service_and_retry_can_recover(self):
        self.write(dojo_result())
        script = self.root / "simulate.py"
        original = script.read_text()
        script.write_text("raise RuntimeError('intentional simulator failure')\n")
        run = self.make_runner()
        self.assertTrue(run.setup()["ready"])
        failed = run.run()
        self.assertFalse(failed["success"])
        self.assertEqual(failed["stages"]["predict"]["status"], "failed")
        failed_dir = run.run_dir
        script.write_text(original)
        self.assertTrue(run.run()["success"])
        self.assertNotEqual(run.run_dir, failed_dir)
        self.assertEqual(len(list(failed_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json"))), 1)
        self.assertEqual(len(list(run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json"))), 1)

    def test_native_stage_roundtrip_and_cache(self):
        self.write(dojo_result())
        registry = Registry()
        registry.register_model(FixturePolicy, source="fixture")
        registry.register_benchmark(FixtureBenchmark, source="fixture")
        run = EvaluationRunner(
            model=FixturePolicy.id,
            benchmark=FixtureBenchmark.id,
            output_dir=self.root / "outputs",
            registry=registry,
            benchmark_options={
                "fixture": str(self.path),
                "tasks": ["stack_bowls"],
                "episodes": 2,
            },
        )
        self.assertTrue(run.setup()["ready"])
        first = run.run()
        self.assertTrue(first["success"])
        self.assertEqual(first["cases"], 1)
        self.assertEqual(first["metrics"]["episodes"], 2)
        report = json.loads((run.run_dir / "native/summary.json").read_text())
        self.assertFalse(report["protocol_complete"])
        self.assertEqual(report["claim_level"], "diagnostic")
        before = FixtureBenchmark.calls
        second = run.run()
        self.assertTrue(second["success"])
        self.assertEqual(FixtureBenchmark.calls, before)
        self.assertEqual(second["stages"]["predict"]["status"], "cached")
        self.assertEqual(
            len(
                (run.run_dir / "native/episode_results.jsonl").read_text().splitlines()
            ),
            2,
        )

    def test_new_physics_experiment_uses_separate_output_directory(self):
        self.write(dojo_result())
        old = self.make_runner()
        self.assertTrue(old.run()["success"])
        original = {path: path.read_bytes() for path in old.run_dir.rglob("result.json")}
        self.assertTrue(original)
        before = FixtureBenchmark.calls
        current = self.make_runner(output="rigid-hierarchy")
        self.assertTrue(current.run()["success"])
        self.assertEqual(FixtureBenchmark.calls, before + 1)
        self.assertNotEqual(current.run_dir, old.run_dir)
        self.assertEqual({path: path.read_bytes() for path in original}, original)
        self.assertEqual(current.run()["stages"]["predict"]["status"], "cached")
        self.assertEqual(FixtureBenchmark.calls, before + 1)

    def test_cuda700_task_is_scored_and_other_task_completes(self):
        self.write(dojo_result())
        fault = self.root / 'cuda_fault.py'
        fault.write_text("import os,sys\nprint('PhysX CUDA error code 700',file=sys.stderr,flush=True)\nos._exit(99)\n")
        original = FixtureBenchmark.execute_task

        def execute(benchmark, case, service, workspace, attempt_dir, context, timeout_seconds):
            if case.id == 'stack_bowls':
                context.command(audited_entry([str(fault)], attempt_dir / 'simulator_imports.json'),
                                python=True, name='fault-simulator', cwd=workspace, timeout_seconds=5)
            return original(benchmark, case, service, workspace, attempt_dir, context, timeout_seconds)

        runner = self.make_runner(tasks=['stack_bowls', 'stack_bowls_random'])
        runner.benchmark.options['cuda700_failure_policy'] = 'score'
        self.assertTrue(runner.setup()['ready'])
        with patch.object(FixtureBenchmark, 'execute_task', execute):
            result = runner.run()
        self.assertTrue(result['success'], result)
        self.assertEqual(result['metrics']['episodes'], 4)
        self.assertEqual(result['metrics']['cuda700_failed_tasks'], 1)
        self.assertEqual(result['metrics']['cuda700_failed_episodes'], 2)
        self.assertEqual(result['metrics']['episode_success_rate'], .25)
        accounted = list(runner.run_dir.glob('rollouts/*/lane-*/tasks/*/*/cuda700-accounted-result.json'))
        self.assertEqual(len(accounted), 1)

    def test_strict_default_cannot_reuse_upstream_accounted_results(self):
        self.write(dojo_result())
        fault = self.root / "cuda_fault.py"
        fault.write_text("import os,sys\nprint('CUDA error 700',file=sys.stderr,flush=True)\nos._exit(99)\n")

        def execute(benchmark, case, service, workspace, attempt_dir, context, timeout_seconds):
            context.command(audited_entry([str(fault)], attempt_dir / "simulator_imports.json"),
                            python=True, name="upstream-fault", cwd=workspace, timeout_seconds=5)

        with patch.object(FixtureBenchmark, "execute_task", execute):
            upstream = self.make_runner()
            upstream.benchmark.options["cuda700_failure_policy"] = "score"
            self.assertTrue(upstream.run()["success"])
            strict = self.make_runner(output="strict")
            result = strict.run()
            self.assertFalse(result["success"])
            self.assertEqual(result["stages"]["predict"]["status"], "failed")
