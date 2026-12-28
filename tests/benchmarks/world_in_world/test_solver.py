"""World-in-World solver arguments, episode filters and results."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit import Artifact, ArtifactBundle
from worldaakit.benchmarks._backends.world_in_world import results
from worldaakit.benchmarks.world_in_world import (
    WORLD_MODEL_NAME,
    WorldInWorldIGNav,
    WorldInWorldManipulation,
)
from worldaakit.benchmarks.world_in_world_aeqa import WorldInWorldAEQA
from worldaakit.benchmarks.world_in_world_ar import WorldInWorldAR
from worldaakit.io import write_json

from .support import ENTRY, RUNTIME


@pytest.mark.parametrize("prefix", ["", "wan-", "cosmos-", "matrix-"])
def test_manipulation_passes_configured_planner_to_solver(registry, prefix):
    cls = registry.benchmark(prefix + "world-in-world-manipulation")
    options = {"eval_sets": ["push_buttons"], "vllm_hosts": ["localhost:8000"]}
    bench = cls({**options, "planner_model": "custom-planner"})
    case = next(bench.cases(None))
    args = bench.solver_command(case, "exp", Path("/ws"), "localhost:7000")
    assert ("model_name=custom-planner" if prefix else "custom-planner") in args
    assert case.metadata["planner_model"] == "custom-planner"
    outputs = {name: Artifact("core.json", data={}) for name in bench.rollout_outputs}
    bench.validate_prediction(ArtifactBundle(case.id, outputs, provenance={"instruments": bench.instruments()}))
    with pytest.raises(ValueError, match="planner_model"):
        bench.validate_prediction(ArtifactBundle(case.id, outputs, provenance={"instruments": cls(options).instruments()}))
    with pytest.raises(ValueError, match="unknown option.*model_name"):
        cls({**options, "model_name": "custom-planner"})
    with pytest.raises(ValueError, match="planner_model"):
        cls({**options, "planner_model": " "})


class SolverTest(unittest.TestCase):
    def test_solver_and_evaluator_commands_own_the_protocol_arguments(self):
        ar = WorldInWorldAR({**RUNTIME, "sam2_host": "sam:6001", "limit": 8, "workers": 2,
                             "solver_args": ["--TTS_ratio=0.5"]})
        case = next(ar.cases(None))
        self.assertEqual(case.id, "ar-episodes-0-8")
        self.assertEqual(case.parameters, {"seed": 42})
        argv = ar.solver_command(case, "exp", None, "127.0.0.1:7000")
        self.assertEqual(argv[:3], ["-u", "-m", "downstream.solver_AR"])
        for flag, value in (("--WM_host", "127.0.0.1:7000"), ("--world_model_type", "text"),
                            ("--world_model_name", WORLD_MODEL_NAME), ("--sam2_host", "sam:6001"),
                            ("--episode_index_last", "8"), ("--worker_num", "2")):
            self.assertEqual(argv[argv.index(flag) + 1], value, flag)
        self.assertIn("--use_WM", argv)
        self.assertEqual(argv[-1], "--TTS_ratio=0.5")
        self.assertEqual(ar.evaluator_command("exp"), [str(ENTRY), "--task", "AR", "--exp-id", "exp"])
        with self.assertRaisesRegex(ValueError, "benchmark option"):
            WorldInWorldAR({**RUNTIME, "sam2_host": "s:1", "solver_args": ["--exp_id=old"]})
        with self.assertRaisesRegex(ValueError, "sam2_host"):
            WorldInWorldAR(RUNTIME).solver_command(case, "exp", None, "127.0.0.1:7000")

        aeqa = WorldInWorldAEQA({**RUNTIME, "grounding_sam2_host": "gd:6002", "evaluator_service": "vllm",
                                 "evaluator_host": "judge:8000", "evaluator_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"})
        argv = aeqa.solver_command(next(aeqa.cases(None)), "exp", None, "127.0.0.1:7000")
        self.assertIn("--defer_official_eval", argv)
        self.assertEqual(argv[argv.index("--grounding_sam2_host") + 1], "gd:6002")
        evaluator = aeqa.evaluator_command("exp")
        self.assertEqual(evaluator[evaluator.index("--service") + 1], "vllm")
        self.assertEqual(evaluator[evaluator.index("--host") + 1], "judge:8000")
        self.assertEqual(evaluator[evaluator.index("--api-key-env") + 1], "OPENAI_API_KEY")
        self.assertNotIn("--openai_key", evaluator)
        with self.assertRaisesRegex(ValueError, "evaluator_service"):
            WorldInWorldAEQA({**RUNTIME, "evaluator_service": "anthropic"})
        self.assertEqual(next(WorldInWorldIGNav(RUNTIME).cases(None)).id, "ignav-episodes-0-all")

    def test_manipulation_runs_the_official_script_with_the_served_world_model(self):
        with self.assertRaisesRegex(ValueError, "eval_sets"):
            WorldInWorldManipulation(RUNTIME)
        with self.assertRaisesRegex(ValueError, "igenex"):
            WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"], "solver_env": "vlm-base"})
        with self.assertRaisesRegex(ValueError, "text-conditioned"):
            WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"], "wm_condition_mode": "action"})
        benchmark = WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons", "stack_cups"],
                                              "simulator_root": "/opt/CoppeliaSim", "limit": 8})
        self.assertEqual(benchmark.test_options({"eval_sets": ["push_buttons"]}), {"eval_sets": ["push_buttons"]})
        self.assertEqual(benchmark.test_options({"limit": "12"}), {"limit": 12})
        with self.assertRaisesRegex(ValueError, "limit"):
            benchmark.test_options({"limit": 0})
        case = next(benchmark.cases(None))
        self.assertEqual(case.id, "manipulation-push_buttons+stack_cups")
        argv = benchmark.solver_command(case, "exp", Path("/ws"), "127.0.0.1:7000")
        self.assertEqual(argv[:2], ["bash", "/ws/downstream/world-in-world-manip/scripts/run_manip.sh"])
        self.assertEqual(argv[2:8], ["vlm-igenex", "exp", "Qwen/Qwen2.5-VL-72B-Instruct-AWQ", "1",
                                     "localhost:8000", "127.0.0.1:7000"])
        self.assertIn("eval_sets=[push_buttons,stack_cups]", argv)
        self.assertIn("wm_condition_mode=zero_shot_text", argv)
        environment = benchmark.environment(Path("/ws"))
        self.assertEqual(environment["COPPELIASIM_ROOT"], "/opt/CoppeliaSim")
        self.assertTrue(environment["PYTHONPATH"].startswith("/ws/downstream/world-in-world-manip"))
        self.assertEqual(benchmark.state_dir("exp", Path("/ws")).parts[-5:],
                         ("running", "vlm-igenex", "rlbench", "Qwen2.5-VL-72B-Instruct-AWQ", "exp"))

    def test_ignav_unpacks_goal_images_only_in_the_run_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "original-data"
            episodes = data / "WIW_datasets" / "eval_datasets" / "IGNav"
            episodes.mkdir(parents=True)
            (episodes / "igdataset_goal_imgs.zip").write_bytes(b"fixture zip")
            (episodes / "episodes_IGNav.json.gz").write_bytes(b"fixture episodes")
            (data / "scene_datasets" / "hm3d" / "val").mkdir(parents=True)
            workspace = root / "run" / "backend" / "world-in-world"
            workspace.mkdir(parents=True)
            benchmark = WorldInWorldIGNav({**RUNTIME, "data": str(data)})

            with patch.object(benchmark, "source_view", return_value=workspace):
                benchmark.materialize(SimpleNamespace(work_dir=root / "run"))

            run_episodes = workspace / "data" / "WIW_datasets" / "eval_datasets" / "IGNav"
            self.assertFalse((workspace / "data").is_symlink())
            self.assertEqual((run_episodes / "igdataset_goal_imgs.zip").read_bytes(), b"fixture zip")
            self.assertTrue((workspace / "data" / "scene_datasets" / "hm3d" / "val").is_dir())
            (run_episodes / "goal_imgs_unzipped").mkdir()
            self.assertFalse((episodes / "goal_imgs_unzipped").exists())

    def test_evaluator_entry_scores_all_ar_episodes_and_keeps_the_key_out_of_argv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "downstream").mkdir()
            (root / "downstream" / "__init__.py").write_text("")
            (root / "downstream" / "evaluator.py").write_text(textwrap.dedent('''
                class Evaluator:
                    def __init__(self, scorer_args, saver_args, blind_result_path="", dataset_args=None):
                        print(repr((saver_args["task"], dataset_args, scorer_args["openai_key"],
                                    scorer_args["openai_base_url"], bool(blind_result_path))))
                    def run(self): pass
            '''))

            def run(arguments, **environment):
                return subprocess.run([sys.executable, str(ENTRY), *arguments], cwd=root, text=True,
                                      capture_output=True, env={"PATH": "/usr/bin:/bin", **environment})

            self.assertEqual(run(["--task", "AR", "--exp-id", "x"]).stdout.strip(),
                             "('AR', None, 'XXXXX', 'https://api.openai.com/v1', False)")
            self.assertEqual(run(["--task", "IGNav", "--exp-id", "x"]).stdout.strip(),
                             "('IGNav', '144', 'XXXXX', 'https://api.openai.com/v1', False)")
            scored = run(["--task", "AEQA", "--exp-id", "x", "--api-key-env", "WIW_KEY"], WIW_KEY="s3cret")
            self.assertEqual(scored.stdout.strip(), "('AEQA', '184', 's3cret', 'https://api.openai.com/v1', True)")
            missing = run(["--task", "AEQA", "--exp-id", "x", "--api-key-env", "WIW_KEY"])
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("WIW_KEY", missing.stderr)
            local = run(["--task", "AEQA", "--exp-id", "x", "--service", "vllm", "--host", "j:8000", "--model", "q"])
            self.assertEqual(local.stdout.strip(), "('AEQA', '184', 'XXXXX', 'http://j:8000/v1', True)")

    def test_results_require_summary_and_evidence_to_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            for index in range(2):
                episode = state / "scene" / f"E00{index}"
                (episode / "A000").mkdir(parents=True)
                (episode / "metrics.jsonl").write_text('{"pred": "chair", "traj_len": 1}')
                (episode / "A000" / "planner_next-1.json").write_text("{}")
            manifest = results.episode_manifest(state)
            self.assertEqual(len(manifest), 2)
            self.assertEqual(len(manifest[0]["steps"]), 1)
            record = {"summary": {"total_size": 1, "correct": 1, "accuracy": 1.0, "mean_traj_len": 1},
                      "details": {"a": {"score": 1, "traj_len": 1}}}
            with self.assertRaisesRegex(ValueError, "covers 1 episodes but 2"):
                results.check_navigation_summary(record, manifest, "AR")
            record["summary"]["total_size"] = 2
            with self.assertRaisesRegex(ValueError, "details cover 1 of 2"):
                results.check_navigation_summary(record, manifest, "AR")
            record["details"]["b"] = {"score": 0, "traj_len": 3, "QA": {"pred": "x", "gt": "y"}}
            results.check_navigation_summary(record, manifest, "AR")
            with self.assertRaisesRegex(ValueError, "missing"):
                results.metrics(record, ("total_size", "sr"), "AR")
            self.assertEqual(results.metrics(record, ("total_size", "accuracy"), "AR"), {"total_size": 2, "accuracy": 1.0})
            self.assertEqual(results.samples(record, "AR")[1], {"episode": "b", "score": 0, "traj_len": 3, "pred": "x", "gt": "y"})
            with self.assertRaisesRegex(RuntimeError, "no per-episode evidence"):
                results.episode_manifest(state / "empty")

    def test_evaluate_reads_the_official_summary_and_records_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WorldInWorldAR({**RUNTIME, "sam2_host": "s:1", "limit": 8})
            case = next(benchmark.cases(None))
            details = {f"e{index}": {"score": index % 2, "traj_len": 2} for index in range(8)}
            summary = root / "metrics.jsonl"
            write_json(summary, {"summary": {"total_size": 8, "correct": 4, "accuracy": 0.5, "mean_traj_len": 2.0},
                                 "details": details})
            episodes = root / "episodes.json"
            write_json(episodes, {"episodes": []})
            prediction = ArtifactBundle(case.id, {"summary": Artifact.file("core.json", summary),
                                                  "episodes": Artifact.file("core.json", episodes)},
                                        provenance={"world_model": {"model": "wan2.2-ti2v-5b"}, "world_model_calls": 40,
                                                    "parameters": {"seed": 42}, "frame_size": [480, 480]})
            result = benchmark.evaluate((case,), (prediction,), None)
            self.assertEqual(result.metrics["accuracy"], 0.5)
            self.assertAlmostEqual(result.metrics["coverage"], 8 / 551)
            self.assertFalse(result.metadata["protocol_complete"])
            self.assertEqual(result.metadata["claim_level"], "diagnostic")
            self.assertEqual(result.metadata["world_model"], {"model": "wan2.2-ti2v-5b"})
            self.assertEqual(result.metadata["instruments"]["planner_model"], "Qwen/Qwen2.5-VL-72B-Instruct-AWQ")
            self.assertEqual(len(result.samples), 8)
            with self.assertRaisesRegex(ValueError, "one completed solver run"):
                benchmark.evaluate((case,), (prediction, prediction), None)
