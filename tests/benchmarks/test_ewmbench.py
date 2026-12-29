from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import yaml

from repo_paths import EXAMPLES
from registry_fixture import builtin_registry
from worldaakit._engine.planner import bind
from worldaakit.contracts import Artifact, EvaluationResult
from worldaakit.io import write_json

import evaluation_fixtures as fixtures
from evaluation_fixtures import FakeContext, JudgeRoleTest, NativeFixtureTest, prediction, touch, video
from worldaakit.benchmarks.ewmbench import EWMBench
from worldaakit.benchmarks._backends.ewmbench.shards import merge

class EWMBenchTest(NativeFixtureTest):
    @staticmethod
    def _fixture(root: Path) -> dict:
        episode = root / "gt_dataset" / "367" / "649524"
        touch(episode / "prompt" / "prompt.txt", b"Place the toast on the plate.")
        touch(episode / "prompt" / "init_frame.png")
        touch(episode / "video" / "frame_00000.jpg")
        repo = root / "repo"
        for name in ("evaluate.py", "dino_config.yaml"):
            touch(repo / name)
        for name in ("video_resize.py", "detection_tracking.py"):
            touch(repo / "processing" / name)
        touch(repo / "EWMBench/caption.py", b"def prepare_prompt(video_path):\n    return 'official prompt'\n"
              b"def inference(model, processor, video_path, prompt):\n    return 'native'\n"
              b"def caption_reference():\n    model = Loader.from_pretrained('checkpoint')\n"
              b"    processor = Processor.from_pretrained('checkpoint')\n")
        checkpoints = {}
        for name in ("dinov2", "clip_vit_b32", "clip_vit_b16", "yolo_world"):
            checkpoints[name] = str(touch(root / "ckpt" / name))
        return {
            "data": str(root / "gt_dataset"),
            "cache_dir": str(root),
            "expected_episodes": 1,
            "trials": 2,
            **checkpoints,
        }

    def test_cases_expand_episodes_into_seeded_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = EWMBench(self._fixture(root))
            cases = tuple(benchmark.cases(None))
            self.assertEqual(
                [case.id for case in cases], ["367-649524-t1", "367-649524-t2"]
            )
            self.assertEqual([case.parameters["seed"] for case in cases], [42, 43])
            self.assertEqual(cases[0].parameters["width"], 640)
            self.assertEqual(cases[0].parameters["height"], 480)
            self.assertEqual(
                cases[0].inputs["prompt"].data, "Place the toast on the plate."
            )
            self.assertEqual(cases[0].metadata["trial"], 1)

    def test_published_dataset_uses_introduction_txt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self._fixture(root)
            prompt = root / "gt_dataset" / "367" / "649524" / "prompt"
            text = (prompt / "prompt.txt").read_bytes()
            (prompt / "prompt.txt").unlink()
            (prompt / "introduction.txt").write_bytes(text)
            cases = tuple(EWMBench(options).cases(None))
            self.assertEqual(
                cases[0].inputs["prompt"].data, "Place the toast on the plate."
            )

    def test_diversity_requires_repeated_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = {**self._fixture(root), "trials": 1}
            with self.assertRaisesRegex(ValueError, "at least two trials"):
                tuple(EWMBench(options).cases(None))

    def test_official_pipeline_order_and_metric_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = EWMBench(self._fixture(root))
            cases = tuple(benchmark.cases(None))
            predictions = tuple(
                prediction(case.id, video=video(root / f"{case.id}.mp4"))
                for case in cases
            )

            def evaluator(arguments, kwargs):
                del kwargs
                if arguments[0] == "ffmpeg":
                    pattern = Path(arguments[-1])
                    touch(pattern.parent / "frame_00000.jpg")
                    touch(pattern.parent / "frame_00001.jpg")
                    return
                if not arguments[0].endswith("evaluate.py"):
                    return
                config = yaml.safe_load(
                    Path(FakeContext.flag(arguments, "--config_path")).read_text()
                )
                trials = {
                    "1": {"hsd": "0.500", "dyn": "0.250", "ndtw": "0.750"},
                    "2": {"hsd": "0.500", "dyn": "0.250", "ndtw": "0.750"},
                }
                write_json(
                    Path(config["save_path"]) / "worldaakit_results.json",
                    {
                        "scene_consistency": [0.7, []],
                        "trajectory_consistency": {"367": {"649524": trials}},
                        "semantics": {
                            "367": {
                                "649524": {
                                    "1": {"BLEUScore": 0.1, "CLIPScore": 80.0},
                                    "2": {"BLEUScore": 0.3, "CLIPScore": 60.0},
                                }
                            }
                        },
                        "logics": {
                            "worldaakit_dataset_367_649524_1": True,
                            "worldaakit_dataset_367_649524_2": False,
                        },
                        "diversity": {"367": {"649524": 0.002}},
                    },
                )
                return

            context = FakeContext(root / "run", evaluator)
            benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
            result = benchmark.evaluate(cases, predictions, context)
            scripts = [
                Path(arguments[0]).name
                for arguments, _ in context.commands
                if arguments[0] != "ffmpeg"
            ]
            self.assertEqual(
                scripts,
                ["video_resize.py", "detection_tracking.py", "evaluate.py"],
            )
            self.assertEqual(result.metrics["scene_consistency"], 0.7)
            self.assertEqual(result.metrics["trajectory.hsd"], 0.5)
            self.assertEqual(result.metrics["trajectory.ndtw"], 0.75)
            self.assertAlmostEqual(result.metrics["semantics.bleu"], 0.2)
            self.assertEqual(result.metrics["semantics.clip"], 70.0)
            self.assertEqual(result.metrics["semantics.logic_constraints"], 0.5)
            self.assertEqual(result.metrics["diversity"], 0.002)
            self.assertEqual(result.metrics["coverage"], 2 / 63)
            self.assertFalse(result.metadata["protocol_complete"])
            staged = next((root / ".state" / "ewmbench").glob("*/attempt-*"))
            self.assertTrue(
                (staged / "gt_dataset" / "367" / "649524" / "video").is_symlink()
            )
            self.assertTrue(
                (
                    staged
                    / "worldaakit_dataset"
                    / "367"
                    / "649524"
                    / "1"
                    / "video"
                    / "frame_00000.jpg"
                ).is_file()
            )


class OfficialSemanticsTest(unittest.TestCase):
    @staticmethod
    def _captions(verdicts):
        trials = {str(i): {"BLEUScore": 0.25, "CLIPScore": 60.0} for i in (1, 2)}
        return {
            "semantics": {"367": {"649524": trials}},
            "logics": {
                f"worldaakit_dataset_367_649524_{i}": value
                for i, value in enumerate(verdicts, 1)
            },
        }

    def test_logic_scores_do_not_treat_negative_strings_as_true(self):
        benchmark = EWMBench()
        for values in ((True, False), ("true", "False"), (" 0 ", "1"), (0, 1)):
            with self.subTest(values=values):
                scores = benchmark._summarize(self._captions(values), ("semantics",))
                self.assertEqual(scores["semantics.logic_constraints"], 0.5)

    def test_logic_scores_require_one_valid_verdict_per_trial(self):
        for values in ((), (True,), (True, False, True), (True, None), (2, True), ("unknown", True)):
            with self.subTest(values=values), self.assertRaisesRegex(RuntimeError, "logic"):
                EWMBench()._summarize(self._captions(values), ("semantics",))

    def test_cached_logic_scores_reuse_raw_verdicts_without_overwriting_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            write_json(path, self._captions(["false", "0"]))
            before = path.read_bytes()
            metric = "semantics.logic_constraints"
            cached = EvaluationResult(
                metrics={metric: 1.0, "coverage": 2 / 63, "semantics.bleu": 0.25},
                artifacts={"raw": Artifact.file("core.json", path)},
            )
            benchmark = EWMBench()
            corrected = benchmark.finalize_result(cached)
            self.assertEqual(corrected.metrics, {**cached.metrics, metric: 0.0})
            self.assertEqual(cached.metrics[metric], 1.0)
            self.assertEqual(benchmark.finalize_result(corrected), corrected)
            self.assertEqual(path.read_bytes(), before)

    def test_cached_logic_scores_require_full_trial_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            write_json(path, self._captions([True]))
            cached = EvaluationResult(
                metrics={"semantics.logic_constraints": 1.0, "coverage": 2 / 63},
                artifacts={"raw": Artifact.file("core.json", path)},
            )
            with self.assertRaisesRegex(RuntimeError, "expected 2 logic verdicts, got 1"):
                EWMBench().finalize_result(cached)

    def test_ewm_scene_uses_frame_denominator_and_preserves_episode_metrics(self):
        raw = merge([
            ({"scene_consistency": [0.2, [{"video_path": "short"}]],
              "diversity": {"task": {"ep1": 0.1}}, "logics": {"trial1": True}}, 2),
            ({"scene_consistency": [0.8, [{"video_path": "long"}]],
              "diversity": {"task": {"ep2": 0.3}}, "logics": {"trial2": False}}, 8),
        ])
        self.assertAlmostEqual(raw["scene_consistency"][0], 0.68)
        scores = EWMBench()._summarize(raw, ("scene_consistency", "diversity"))
        self.assertAlmostEqual(scores["diversity"], 0.2)
        self.assertEqual(len(raw["logics"]), 2)


class RecoveryTest(unittest.TestCase):
    def test_ewm_default_resume_reuses_success_and_invalidates_changed_judge(self):
        from worldaakit.benchmarks._backends.ewmbench import shards
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = EWMBench({"data": str(root / "data"), "gpus": "0,1",
                                 **{key: str(root / key) for key in EWMBench.checkpoint_options}})
            context = FakeContext(root / "run", None)
            model = benchmark.scoring_backends["caption_judge"][0]
            benchmark.judges = {"caption_judge": SimpleNamespace(identity=benchmark.evaluation_metadata()["scorers"]["caption_judge"])}
            cases, predictions, calls = [], [], []
            for episode in ("e1", "e2"):
                touch(root / "data/task" / episode / "video/frame.jpg")
                for trial in (1, 2):
                    case = benchmark.case(f"{episode}-{trial}", inputs={"image": touch(root / "image.png"), "prompt": "move"},
                                          metadata={"task": "task", "episode": episode, "trial": trial})
                    cases.append(case)
                    predictions.append(fixtures.prediction(case.id, video=fixtures.video(root / f"{case.id}.mp4")))
            fail = True

            def run(batch, predictions, context, out, gpu, rank):
                calls.append(rank)
                if rank == 1 and fail:
                    raise RuntimeError("interrupted shard")
                episode = batch[0].metadata["episode"]
                for case in batch:
                    frames = out / "worldaakit_dataset/task" / episode / str(case.metadata["trial"]) / "video"
                    touch(frames / "0.jpg")
                    touch(frames / "1.jpg")
                write_json(out / "output/worldaakit_results.json", {
                    "diversity": {"task": {episode: 0.4}}, "scene_consistency": [0.7, []],
                    "trajectory_consistency": {"task": {episode: {"1": {"hsd": 0.2, "dyn": 0.3, "ndtw": 0.4}}}},
                    "semantics": {"task": {episode: {"1": {"BLEUScore": 0.5, "CLIPScore": 60.0}}}},
                    "logics": {episode: True},
                })

            def evaluate():
                return shards.evaluate(benchmark, tuple(cases), tuple(predictions), context, root / "official")

            with patch.object(benchmark, "_run_shard", side_effect=run):
                with self.assertRaisesRegex(RuntimeError, "interrupted shard"):
                    evaluate()
                self.assertEqual(sorted(calls), [0, 1])
                fail = False
                raw = evaluate()
                self.assertEqual(calls.count(0), 1)
                self.assertEqual(calls.count(1), 2)
                self.assertAlmostEqual(raw["scene_consistency"][0], 0.7)
                model.options["gpus"] = "4,5"  # Runtime placement does not invalidate scores.
                evaluate()
                self.assertEqual(len(calls), 3)
                benchmark.scoring_backends["caption_judge"][3]["max_tokens"] = 1024
                evaluate()
                self.assertEqual(len(calls), 5)
                evaluate()
                self.assertEqual(len(calls), 5)
                model.options["checkpoint"] = str(root / "other-judge")
                benchmark.judges["caption_judge"].identity = benchmark.evaluation_metadata()["scorers"]["caption_judge"]
                evaluate()
                self.assertEqual(len(calls), 7)
                context.reuse_results = False
                evaluate()
                self.assertEqual(len(calls), 9)

    def test_ewm_trials_stay_together_and_completed_shards_are_reused(self):
        from worldaakit.benchmarks._backends.ewmbench import shards
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = EWMBench({"data": str(root / "data"), "gpus": "3,6", "dimensions": ["diversity"],
                                 **{key: str(root / key) for key in EWMBench.checkpoint_options}})
            cases, predictions = [], []
            for episode in ("e1", "e2", "e3"):
                touch(root / "data" / "task" / episode / "video/frame.jpg")
                for trial in (1, 2):
                    case = benchmark.case(f"{episode}-{trial}", inputs={"image": touch(root / "image.png"), "prompt": "move"},
                                          metadata={"task": "task", "episode": episode, "trial": trial})
                    cases.append(case)
                    predictions.append(fixtures.prediction(case.id, video=fixtures.video(root / f"{case.id}.mp4")))
            calls = []

            def run(batch, predictions, context, out, gpu, rank):
                calls.append((gpu, [case.id for case in batch]))
                for episode in {case.metadata["episode"] for case in batch}:
                    self.assertEqual(sum(case.metadata["episode"] == episode for case in batch), 2)
                write_json(out / "output/worldaakit_results.json",
                           {"diversity": {"task": {case.metadata["episode"]: 0.4 for case in batch}}})

            context = FakeContext(root / "run", None)
            with patch.object(benchmark, "_run_shard", side_effect=run):
                result = shards.evaluate(benchmark, tuple(cases), tuple(predictions), context, root / "official")
                self.assertEqual(len(result["diversity"]["task"]), 3)
                self.assertEqual({gpu for gpu, _ in calls}, {"3", "6"})
                shards.evaluate(benchmark, tuple(cases), tuple(predictions), context, root / "official")
                self.assertEqual(len(calls), 2)


class JudgeBoundaryTest(JudgeRoleTest):
    def test_caption_direct_role_preserves_frames_prompt_and_reuses_content(self):
        from worldaakit.benchmarks._backends.ewmbench import caption
        with tempfile.TemporaryDirectory() as directory:
            root, calls = Path(directory), []
            benchmark, context = self.roles(root, EWMBench, "caption_judge", calls)
            source = touch(root / "repo/EWMBench/caption.py",
                           b"def prepare_prompt(video_path):\n    return 'official prompt'\n")
            official = root / "official"
            frame = touch(official / "worldaakit_dataset/task/episode/1/video/02.jpg", b"two")
            touch(frame.parent / "01.jpg", b"one")
            touch(official / "gt_dataset/task/episode/video/01.jpg", b"reference")
            case = SimpleNamespace(metadata={"task": "task", "episode": "episode", "trial": 1})
            with patch.object(benchmark, "_repo", return_value=source.parents[1]):
                caption.evaluate(benchmark, context, official, [case])
                caption.evaluate(benchmark, context, official, [case])
                self.assertEqual(len(calls), 2)
                frame.write_bytes(b"changed")
                caption.evaluate(benchmark, context, official, [case])
            self.assertEqual(len(calls), 3)
            self.assertEqual([Path(f.uri).name for f in calls[0].inputs["frames"]], ["01.jpg", "02.jpg"])
            self.assertEqual(calls[0].inputs["prompt"].data, "official prompt")
            self.assertEqual(calls[0].parameters["total_pixels"], 20480 * 28 * 28)


class JudgeContractTest(unittest.TestCase):
    def test_private_scorer_prepares_its_environment_and_output(self):
        benchmark = EWMBench()
        model, operation, outputs, _ = benchmark.scoring_backends["caption_judge"]
        self.assertIn("text", outputs)
        self.assertIn("text", model.spec().endpoint(operation).outputs)
        model.options["checkpoint"] = "/fixture/checkpoint"
        self.assertIn(model.runtime_id, model.requirements_for_run())


class MetricSelectionTest(unittest.TestCase):
    def test_skipped_metrics_do_not_require_unused_roles_or_weights(self):
        self.assertNotIn("caption_judge", EWMBench({"dimensions": ["diversity"]}).scorers)
        self.assertEqual(EWMBench({"dimensions": ["diversity"]}).runtime_for_run().assets,
                         ("{data}", "{clip_vit_b32}"))


class CoverageTest(unittest.TestCase):
    def test_partial_dimensions_are_not_reported_as_complete(self):
        from worldaakit.benchmarks._backends.ewmbench import shards
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = FakeContext(root / "run", None)
            benchmark = EWMBench({"dimensions": ["diversity"]})
            with patch.object(shards, "evaluate", return_value={}), patch.object(
                benchmark, "_summarize", return_value={"diversity": 0.5}
            ):
                benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
                result = benchmark.evaluate((None,) * 63, (), context)
            self.assertFalse(result.metadata["protocol_complete"])
            self.assertNotIn("caption_judge", result.metadata)


class IntegrationTest(unittest.TestCase):
    def test_discovery_and_suite_contract(self):
        import os
        from worldaakit.suite import load_suite
        from worldaakit.runner import EvaluationRunner
        registry = builtin_registry()
        self.assertIn("ewmbench", registry.benchmark_ids())
        selection = {}
        with patch.dict(os.environ, selection):
            config = load_suite(EXAMPLES / "ewmbench/wan2.2-5b.yaml")
        self.assertEqual(len(config.runs), 1)
        run = config.runs[0]
        self.assertEqual(run.benchmark.id, "ewmbench")
        bind(registry.model(run.model.id).spec(), EWMBench.spec(), endpoint=run.model.endpoint)
        EvaluationRunner._reject_secrets(run.model.options, run.model.parameters, run.benchmark.options)
