from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from repo_paths import EXAMPLES

from worldaakit._engine.planner import Planner
from worldaakit.registry import default_registry
from worldaakit.suite import load_suite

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
