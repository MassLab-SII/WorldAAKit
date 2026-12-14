from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from worldaakit._engine.planner import Planner
from worldaakit.adapter import ModelAdapter
from worldaakit.benchmarks._backends.robodojo.results import (
    aggregate_robodojo,
    parse_robodojo_result,
)
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.protocols import ROBOT_ROBODOJO_EEF
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness.audit import audited_entry
from worldaakit.options import Option
from worldaakit.registry import Registry, default_registry
from worldaakit.runner import EvaluationRunner
from worldaakit.runtime import Runtime
from worldaakit.suite import load_suite

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
LIBERO, LIBERO10, TWIN, DOJO = (40, 2000), (10, 500), (50, 5000), (54, 2100)
# Each published result's reproduction config: model, benchmark, bound contract, tasks, episodes.
REPRODUCTIONS = {
    "libero/pi05_libero_unified.yaml": ("pi05", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/openwam_libero_unified.yaml": ("openwam-alpha-libero", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/cosmos3_nano_libero_unified.yaml": ("cosmos3-nano-policy", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/cosmos3_edge_selftrained_libero_unified.yaml": (
        "cosmos3-edge-policy", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/cosmos3_super_selftrained_libero_unified.yaml": (
        "cosmos3-super-policy", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/vpp2_libero_unified.yaml": ("vpp2", "libero", "robot.libero.osc_pose", LIBERO),
    "libero/internw0_delta_libero_unified.yaml": ("internw0-delta", "libero", "robot.libero.osc_pose_joints", LIBERO),
    "libero/qwen3.8-27b_libero_feedback.yaml": ("hf-chat", "libero", "chat", LIBERO),
    "libero/api_libero_feedback.yaml": ("openai-chat", "libero", "chat", LIBERO),
    "libero/api_libero_feedback_protocol_a.yaml": ("openai-chat", "libero", "chat", (40, 400)),
    "robotwin2/openwam_robotwin2_full.yaml": ("openwam-alpha-robotwin", "robotwin2", "robot.robotwin.eef", TWIN),
    "robotwin2/openwam_robotwin2_clean2random.yaml": ("openwam-alpha-robotwin", "robotwin2", "robot.robotwin.eef", TWIN),
    "robotwin2/pi05_robotwin2.yaml": ("pi05", "robotwin2", "robot.robotwin.joint", TWIN),
    "robotwin2/vpp2_robotwin2.yaml": ("vpp2", "robotwin2", "robot.robotwin.joint", TWIN),
    "robotwin2/internw0_delta_robotwin2.yaml": ("internw0-delta", "robotwin2", "robot.robotwin.joint", TWIN),
    "robotwin2/cosmos3_edge_robotwin2.yaml": ("cosmos3-edge-policy", "robotwin2", "robot.robotwin.joint", TWIN),
    "robotwin2/cosmos3_super_robotwin2.yaml": ("cosmos3-super-policy", "robotwin2", "robot.robotwin.joint", TWIN),
    "robotwin2/cosmos3_nano_robotwin2.yaml": ("cosmos3-nano-policy", "robotwin2", "robot.robotwin.joint", TWIN),
    "robodojo/pi05_robodojo.yaml": ("pi05", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/openwam_robodojo.yaml": ("openwam-alpha-robodojo", "robodojo", "robot.robodojo.eef", DOJO),
    "robodojo/vpp2_robodojo.yaml": ("vpp2", "robodojo", "robot.robodojo.eef", DOJO),
    "robodojo/internw0_delta_robodojo.yaml": ("internw0-delta", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/cosmos3_edge_robodojo.yaml": ("cosmos3-edge-policy", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/cosmos3_super_robodojo.yaml": ("cosmos3-super-policy", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/cosmos3_nano_robodojo_fluxvla.yaml": ("cosmos3-nano-policy", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/cosmos3_nano_robodojo_selftrained.yaml": ("cosmos3-nano-policy", "robodojo", "robot.robodojo.joint", DOJO),
    "robodojo/openai_chat_robodojo.yaml": ("openai-chat", "robodojo", "chat", DOJO),
}
# Examples that are not single-result reproductions: one-task smoke runs, a diagnostic and the suite of every unified LIBERO policy.
OTHER_EXAMPLES = {"libero/libero_openwam_example.yaml", "robotwin2/robotwin_openwam_example.yaml", "robodojo/robodojo_openwam_example.yaml",
                  "libero/libero_unified.yaml"}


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


class NativeRoboticsTests(unittest.TestCase):
    def test_openwam_examples_select_one_task_and_bind_the_declared_model(self):
        registry = default_registry()
        for filename, task, checkpoint in [
            ("libero/libero_openwam_example.yaml", "libero_spatial/0", "OpenWAM-Alpha-Sim-LIBERO"),
            ("robotwin2/robotwin_openwam_example.yaml", "adjust_bottle", "OpenWAM-Alpha-Sim-RoboTwin-Full"),
            ("robodojo/robodojo_openwam_example.yaml", "stack_bowls", "OpenWAM-Alpha-Sim-RoboDojo"),
        ]:
            with (
                self.subTest(filename=filename),
                tempfile.TemporaryDirectory() as directory,
                patch.dict("os.environ", {"WORLDAAKIT_MODELS": directory}),
            ):
                run = load_suite(EXAMPLES / filename).runs[0]
                model = registry.model(run.model.id)(run.model.options)
                benchmark = registry.benchmark(run.benchmark.id)(run.benchmark.options)
                selected = benchmark.selected_tasks()
                self.assertEqual(list(selected), [task])
                self.assertEqual(selected[task]["episodes"], 1)
                self.assertEqual(model.path("checkpoint"), Path(directory) / "OpenWAM" / checkpoint)
                decision = Planner().plan(model.spec(), benchmark.spec())
                self.assertIsNotNone(decision.binding, decision.reasons)

    def test_reproduction_configs_bind_complete_benchmarks(self):
        paths = {path.relative_to(EXAMPLES).as_posix()
                 for group in ("libero", "robotwin2", "robodojo")
                 for path in (EXAMPLES / group).glob("*.yaml")}
        self.assertEqual(paths, set(REPRODUCTIONS) | OTHER_EXAMPLES)
        registry = default_registry()
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict("os.environ", {"WORLDAAKIT_MODELS": directory, "WORLDAAKIT_DATA": directory}):
            for filename, (model_id, benchmark_id, protocol, (tasks, episodes)) in REPRODUCTIONS.items():
                with self.subTest(filename=filename):
                    (run,) = load_suite(EXAMPLES / filename).runs
                    self.assertEqual((run.model.id, run.benchmark.id), (model_id, benchmark_id))
                    self.assertEqual(registry.model(model_id).id, model_id, "use the canonical model ID")
                    self.assertNotIn("tasks", run.benchmark.options)
                    model, benchmark = registry.model(model_id), registry.benchmark(benchmark_id)
                    decision = Planner().plan(model.spec(), benchmark.spec())
                    self.assertEqual(decision.binding.protocol if decision.binding else decision.reasons, protocol)
                    model.implementation_for(protocol)(run.model.options)
                    selected = benchmark.implementation_for(protocol)(run.benchmark.options).selected_tasks()
                    self.assertEqual((len(selected), sum(t["episodes"] for t in selected.values())), (tasks, episodes))
                    if benchmark_id == "robodojo":
                        self.assertEqual(run.benchmark.options["seed"], 1)
                        self.assertIs(run.benchmark.options["accept_isaac_eula"], False)

    def test_unified_libero_suite_matches_the_single_configs(self):
        def settings(run):
            options = {k: v for k, v in run.benchmark.options.items() if k != "episode_cache_dir"}
            return run.model.id, run.model.options, run.benchmark.id, options

        suite = [settings(run) for run in load_suite(EXAMPLES / "libero/libero_unified.yaml").runs]
        singles = [settings(load_suite(EXAMPLES / name).runs[0]) for name in REPRODUCTIONS
                   if name.endswith("_libero_unified.yaml")]
        self.assertEqual(suite, singles)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "result.json"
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

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, value):
        self.path.write_text(json.dumps(value))
        return self.path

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
            ("pi05-robodojo-sim10", "robodojo", True),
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

    def test_unknown_or_empty_task_scope_rejected(self):
        for selected in [[], ["invented"], ["stack_bowls", "stack_bowls"]]:
            with self.assertRaises(ValueError):
                RoboDojo({"tasks": selected}).selected_tasks()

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


class NativeEntryTest(unittest.TestCase):
    def test_robodojo_failure_survives_native_zero_exit_callback(self):
        from worldaakit.benchmarks._backends.robodojo.diagnostics import (
            execution_scope,
        )

        cases = (("RuntimeError('native action failed')", 1, "simulation_app.simulation_app"),
                 ("SystemExit(7)", 7, "isaacsim.simulation_app.simulation_app"))
        for failure, code, module_name in cases:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'failed_engine.py'
                script.write_text(
                    "import atexit, os, sys, types\n"
                    f"name = {module_name!r}\n"
                    "sys.modules[name] = types.ModuleType(name)\n"
                    "atexit.register(lambda: os._exit(0))\n"
                    f"raise {failure}\n"
                )
                record = root / 'imports.json'
                result = subprocess.run(
                    [sys.executable, *audited_entry([str(script)], record, hooks=(execution_scope,))],
                    env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[2] / 'src')},
                    capture_output=True, text=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, code)
                self.assertEqual(json.loads(record.read_text())['capture_phase'], 'python_finally')
                failure_record = json.loads(record.with_suffix('.failed-exit.json').read_text())
                self.assertEqual(failure_record['exit_code'], code)
                self.assertEqual(failure_record['status'], 'preserved_native_error')

    def test_robodojo_failure_exits_when_native_threads_stall(self):
        from worldaakit.benchmarks._backends.robodojo.diagnostics import (
            execution_scope,
        )

        for failure, code in (("NativeFailure('model transport failed')", 1), ("SystemExit(7)", 7)):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'failed_engine.py'
                script.write_text(
                    "import threading\n"
                    "from worldaakit.harness import audit\n"
                    "guard = audit.bound_failure_exit\n"
                    "audit.bound_failure_exit = lambda error: guard(error, timeout_seconds=.2)\n"
                    "class NativeFailure(BaseException): pass\n"
                    "threading.Thread(target=threading.Event().wait, daemon=False).start()\n"
                    f"raise {failure}\n"
                )
                record = root / 'imports.json'
                result = subprocess.run(
                    [sys.executable, *audited_entry([str(script)], record, hooks=(execution_scope,))],
                    env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[2] / 'src')},
                    capture_output=True, text=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, code)
                imports = json.loads(record.read_text())
                self.assertEqual(imports['capture_phase'], 'python_finally')
                self.assertIn('threading', imports['origins'])
                failure_record = json.loads(record.with_suffix('.failed-exit.json').read_text())
                self.assertEqual(failure_record['exit_code'], code)
                self.assertEqual(failure_record['status'], 'forced_after_native_error')
                if code == 1:
                    self.assertIn('NativeFailure: model transport failed', result.stderr)
                    self.assertIn('NativeFailure: model transport failed', failure_record['traceback'])

    def test_robodojo_failure_preserves_evidence_when_cleanup_stalls(self):
        from worldaakit.benchmarks._backends.robodojo.diagnostics import (
            execution_scope,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'failed_cleanup.py'
            script.write_text(
                "import os, threading\n"
                "from worldaakit.benchmarks._backends.robodojo import diagnostics\n"
                "from worldaakit.harness import audit\n"
                "guard = audit.bound_failure_exit\n"
                "audit.bound_failure_exit = lambda error: guard(error, timeout_seconds=.2)\n"
                "os.environ['WORLDAAKIT_ISAAC_RECEIPT'] = 'fixture'\n"
                "diagnostics.install = lambda: threading.Event().wait\n"
                "with diagnostics.execution_scope():\n"
                "    raise RuntimeError('cleanup stalled after failure')\n"
            )
            record = root / 'imports.json'
            result = subprocess.run(
                [sys.executable, *audited_entry([str(script)], record, hooks=(execution_scope,))],
                env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[2] / 'src')},
                capture_output=True, timeout=5, check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(record.read_text())['capture_phase'], 'native_exception')
            failure = json.loads(record.with_suffix('.failed-exit.json').read_text())
            self.assertIn('RuntimeError: cleanup stalled after failure', failure['traceback'])

    def test_robodojo_completed_entry_keeps_its_exit_status(self):
        from worldaakit.benchmarks._backends.robodojo.diagnostics import (
            execution_scope,
        )

        for ending, code in (("pass", 0), ("raise SystemExit(0)", 0), ("raise SystemExit(9)", 9)):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'engine.py'
                script.write_text(ending + '\n')
                record = root / 'imports.json'
                result = subprocess.run(
                    [sys.executable, *audited_entry([str(script)], record, hooks=(execution_scope,))],
                    env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[2] / 'src')},
                    capture_output=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, code)
                self.assertEqual(json.loads(record.read_text())['capture_phase'], 'python_finally')
                self.assertFalse(record.with_suffix('.failed-exit.json').exists())

    def test_shutdown_hook_records_before_native_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'engine.py'
            script.write_text('import os,sys\nsys._worldaakit_record_imports("before_native_shutdown")\nos._exit(0)\n')
            record = root / 'imports.json'
            result = subprocess.run(
                [sys.executable, *audited_entry([str(script)], record)],
                env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[2] / 'src')},
                check=False,
            )
            self.assertEqual(result.returncode, 0)
            data = json.loads(record.read_text())
            self.assertEqual(data['capture_phase'], 'before_native_shutdown')
            self.assertIn('os', data['origins'])


if __name__ == "__main__":
    unittest.main()
