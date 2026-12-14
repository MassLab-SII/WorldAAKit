from __future__ import annotations
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from worldaakit._engine.planner import bind
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.registry import Registry

import evaluation_fixtures as fixtures
from evaluation_fixtures import FakeContext, JudgeRoleTest, NativeFixtureTest, prediction, touch, video
from worldaakit.benchmarks.dreamgenbench import DreamGenBench
from worldaakit.benchmarks._backends.dreamgenbench.physics_judge import VideoConPhysics

JUDGE_ID = '"Qwen/Qwen2.5-VL-7B-Instruct"'

class DreamGenBenchTest(NativeFixtureTest):
    instruction = "Use the left hand to pick up the cup."

    @classmethod
    def _fixture(cls, root: Path) -> dict:
        split = root / "data" / "gr1_object"
        stem = f"0_{cls.instruction}"
        touch(split / f"{stem}.png")
        touch(split / f"{stem}.txt", cls.instruction.encode())
        package = root / "repo" / "dreamgenbench"
        loaders = (f"def load_model(device):\n    return Model.from_pretrained({JUDGE_ID})\n"
                   f"def load_processor():\n    return Processor.from_pretrained({JUDGE_ID})\n")
        touch(package / "utils.py", loaders.encode())
        touch(package / "eval_qwen_pa.py", (loaders +
              "def evaluate():\n    for vid_path in []:\n"
              "        user_text = 'physics prompt'\n        messages = []\n        # prepare inputs\n        output = []\n"
              "        raw_reply = output[0].strip()\n").encode())
        touch(package / "eval_sr_qwen_whole.py", (
            "def evaluate(video_dir, output_csv, device, zeroshot=False):\n    for vid_path in []:\n"
            '        if "cogvideo" in vid_path:\n            pass\n'
            '        elif "hunyuan" in vid_path:\n            pass\n'
            "        if zeroshot:\n            user_text = 'strict: ' + prompt\n        else:\n            user_text = 'instruction: ' + prompt\n"
            "        messages = []\n        # Apply chat template\n        output = []\n"
            "        raw_reply = output[0].strip()\n"
            "evaluate(args.video_dir, args.output_csv, args.device)\n").encode())
        return {
            "data": str(root / "data"),
            "cache_dir": str(root),
            "judge": "qwen2.5-vl-7b",
            "splits": ["gr1_object"],
            "expected_samples": 1,
        }

    def test_cases_follow_official_file_naming(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = tuple(DreamGenBench(self._fixture(root)).cases(None))
            self.assertEqual([case.id for case in cases], ["gr1_object-000"])
            self.assertEqual(cases[0].inputs["prompt"].data, self.instruction)
            self.assertEqual(cases[0].metadata["stem"], f"0_{self.instruction}")
            self.assertEqual(cases[0].parameters["frames"], 49)

    def test_native_prompt_extraction_does_not_execute_model_loaders(self):
        from worldaakit.benchmarks._backends.dreamgenbench.judge import prompt
        with tempfile.TemporaryDirectory(prefix="cogvideo-hunyuan-") as directory:
            root = Path(directory)
            self._fixture(root)
            self.assertEqual(prompt(root / "repo", "instruction", "move cup", False), "instruction: move cup")
            self.assertEqual(prompt(root / "repo", "physics", "move cup", False), "physics prompt")

    def test_zeroshot_selects_the_official_prompt_branch(self):
        from worldaakit.benchmarks._backends.dreamgenbench.judge import prompt
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._fixture(root)
            self.assertEqual(prompt(root / "repo", "instruction", "move cup", True), "strict: move cup")

    def test_physics_alignment_combines_both_official_halves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = DreamGenBench(self._fixture(root))
            cases = tuple(benchmark.cases(None))
            predictions = (
                prediction(cases[0].id, video=video(root / "generated.mp4")),
            )

            def judge(arguments, kwargs):
                del kwargs
                output = Path(FakeContext.flag(arguments, "--output_csv"))
                output.parent.mkdir(parents=True, exist_ok=True)
                verdict = "1" if "eval_sr_qwen_whole" in arguments[1] else "0"
                with output.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(("video_path", "prompt", "prediction"))
                    writer.writerow(("video.mp4", "prompt", verdict))

            context = FakeContext(root / "run", judge)
            benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
            result = benchmark.evaluate(cases, predictions, context)
            self.assertEqual(result.metrics["instruction_following"], 100.0)
            self.assertEqual(result.metrics["instruction_following.gr1_object"], 100.0)
            self.assertEqual(result.metrics["physics_alignment.pa_i"], 0.0)
            self.assertEqual(result.metrics["physics_alignment"], 40.0)
            self.assertTrue(result.metadata["physics_alignment_complete"])
            self.assertEqual(result.metrics["coverage"], 1 / 126)
            staged = (
                context.run_dir
                / "official"
                / "dreamgenbench"
                / "videos"
                / "gr1_object"
                / f"0_{self.instruction}.mp4"
            )
            self.assertTrue(staged.is_file())

    def test_non_binary_raw_reply_keeps_official_zero_verdict(self):
        from worldaakit.benchmarks._backends.dreamgenbench import judge
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = DreamGenBench(self._fixture(root))
            context = FakeContext(root / "run", None)
            context.role = lambda name: SimpleNamespace(invoke=lambda *args, **kwargs: ArtifactBundle(case_id="fixture", outputs={
                "text": Artifact.value("core.text", "maybe"),
                "sampling_state": Artifact.value("core.json", {}),
            }))
            video = str(touch(root / "0_move.mp4"))
            benchmark.judges = {"judge": context.role("judge")}
            first, second = judge.evaluate(benchmark, context, root / "official", {"split": {video: "move"}})
            self.assertEqual((first["split"], second["split"]), (0, 0))


class RecoveryTest(unittest.TestCase):
    def test_dreamgen_keeps_sample_denominator_with_direct_role(self):
        from worldaakit.benchmarks._backends.dreamgenbench import judge
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = DreamGenBench(DreamGenBenchTest._fixture(root))
            videos = {str(touch(root / f"{i}_move.mp4", str(i).encode())): "move" for i in range(3)}
            context = FakeContext(root / "run", None)
            replies = iter(("1", "1", "0", "1", "1", "0"))
            context.role = lambda name: SimpleNamespace(invoke=lambda *args, **kwargs: fixtures.ArtifactBundle(case_id="fixture", outputs={
                "text": Artifact.value("core.text", next(replies)),
                "sampling_state": Artifact.value("core.json", {}),
            }))
            with patch.object(benchmark, "_repo", return_value=root / "repo"):
                benchmark.judges = {"judge": context.role("judge")}
                values, physics = judge.evaluate(benchmark, context, root / "official", {"split": videos})
            self.assertAlmostEqual(values["split"], 200 / 3)
            self.assertEqual(values, physics)
            self.assertFalse(context.commands)


class JudgeBoundaryTest(JudgeRoleTest):
    def test_dreamgen_direct_role_caches_answers_and_continues_sampling_state(self):
        from worldaakit.benchmarks._backends.dreamgenbench import judge
        with tempfile.TemporaryDirectory() as directory:
            root, calls = Path(directory), []
            DreamGenBenchTest._fixture(root)
            benchmark, context = self.roles(root, DreamGenBench, "judge", calls)
            videos = {str(touch(root / f"{i}_move.mp4", bytes([i]))): "move" for i in range(2)}
            with patch.object(benchmark, "_repo", return_value=root / "repo"):
                for _ in range(2):
                    judge.evaluate(benchmark, context, root / "official", {"split": videos})
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0].inputs["content"].data[0]["type"], "text")
            self.assertEqual(calls[1].inputs["sampling_state"].data, {"step": 1})
            self.assertEqual(calls[2].inputs["sampling_state"].data, {})
            self.assertEqual(calls[2].inputs["content"].data[0], {"type": "video", "index": 0})
            self.assertEqual(calls[0].parameters, {"max_tokens": 4, "seed": 0})


class JudgeContractTest(unittest.TestCase):
    def test_private_scorer_prepares_its_environment_and_output(self):
        benchmark = DreamGenBench()
        model, operation, outputs, _ = benchmark.scoring_backends["judge"]
        self.assertIn("sampling_state", outputs)
        self.assertIn("sampling_state", model.spec().endpoint(operation).outputs)
        model.options["checkpoint"] = "/fixture/checkpoint"
        self.assertIn(model.runtime_id, model.requirements_for_run())



class RuntimeTest(unittest.TestCase):
    def test_roles_declare_secondary_environments_and_pinned_sources(self):
        Registry.discover(strict=True)
        for benchmark, role, model, environment in (
            (DreamGenBench, "physics_judge", VideoConPhysics, "worldaakit-videophy"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                env_file = touch(Path(directory) / "environment.yaml", b"name: fixture\n")
                adapter = benchmark({role: {"model": model.id,
                                           "options": {"environment_file": str(env_file),
                                                       "cache_dir": directory, "checkpoint": directory}}})
                backend = adapter.scoring_backends[role][0]
                requirements = backend.requirements_for_run()
                serialized = str(requirements)
                self.assertIn(environment, serialized)
                self.assertIn(str(env_file), serialized)
                self.assertIn(model.runtime.sources[0]["revision"], serialized)
                self.assertIn(backend.runtime_id, requirements)

    def test_wrong_helper_protocol_is_rejected_during_planning(self):
        Registry.discover(strict=True)
        with self.assertRaisesRegex(ValueError, "physics_judge"):
            DreamGenBench({"physics_judge": "pavrm-qwen3vl-a3b"}).evaluation_resources()


class MediaContractTest(unittest.TestCase):
    def test_private_judge_accepts_ordered_images_video_and_sampling_state(self):
        backend, operation, outputs, _ = DreamGenBench().scoring_backends["judge"]
        endpoint = backend.spec().endpoint(operation)
        self.assertEqual(set(endpoint.inputs), {"content", "images", "videos", "sampling_state"})
        self.assertEqual(set(outputs), {"text", "sampling_state"})

class IntegrationTest(unittest.TestCase):
    def test_discovery_and_suite_contract(self):
        import os
        from worldaakit.suite import load_suite
        from worldaakit.runner import EvaluationRunner
        registry = Registry.discover(strict=True)
        self.assertIn("dreamgenbench", registry.benchmark_ids())
        selection = {}
        with patch.dict(os.environ, selection):
            config = load_suite(Path(__file__).resolve().parents[2] / "examples/dreamgenbench/wan2.2-5b.yaml")
        self.assertEqual(len(config.runs), 1)
        run = config.runs[0]
        self.assertEqual(run.benchmark.id, "dreamgenbench")
        bind(registry.model(run.model.id).spec(), DreamGenBench.spec(), endpoint=run.model.endpoint)
        EvaluationRunner._reject_secrets(run.model.options, run.model.parameters, run.benchmark.options)
