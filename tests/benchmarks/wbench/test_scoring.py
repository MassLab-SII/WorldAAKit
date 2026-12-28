from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation_fixtures import FakeContext, NativeFixtureTest, prediction, start_patch, video

from worldaakit.adapter import ModelAdapter
from worldaakit.benchmarks.wbench import WBench
from worldaakit.io import read_json, write_json

from .data import fixture


class WBenchTest(NativeFixtureTest):
    def setUp(self):
        super().setUp()
        self.vlm = start_patch(self, patch("worldaakit.benchmarks._backends.wbench.judge.evaluate"))

    @staticmethod
    def _evaluate_navi(benchmark, root, *, clips=()):
        def evaluator(arguments, kwargs):
            if FakeContext.flag(arguments, "--phase") == "report":
                work_dir = Path(FakeContext.flag(arguments, "--work_dir"))
                section = {name: {"mean": 0.5, "n": 1} for name in benchmark._selected_metrics()}
                write_json(
                    work_dir / "worldaakit" / "evaluation" / "report.json",
                    {"model": "worldaakit", "n_cases": 1, "n_navi": 1, "full": section, "navi": section},
                )

        context = FakeContext(root / "run", evaluator)
        benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
        case, = benchmark.cases(None)
        outputs = {"video": video(root / "combined.mp4")}
        if clips:
            outputs["clips"] = clips
        return benchmark.evaluate((case,), (prediction(case.id, **outputs),), context), context

    def test_navi_split_keeps_only_navigation_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = fixture(root)
            self.assertEqual(
                [case.id for case in WBench(options).cases(None)], ["1", "2"]
            )
            navi = WBench({**options, "split": "navi"})
            cases = tuple(navi.cases(None))
            self.assertEqual([case.id for case in cases], ["1"])
            self.assertEqual(cases[0].metadata["turns"], 2)
            self.assertEqual(set(cases[0].inputs), {"image"})
            self.assertEqual(cases[0].metadata["generation"]["id"], "1")

    def test_official_phases_clips_and_leaderboard_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench({**fixture(root), "split": "navi"})
            clips = tuple(video(root / f"turn_{index}.mp4") for index in range(2))
            result, context = self._evaluate_navi(benchmark, root, clips=clips)
            phases = [
                FakeContext.flag(arguments, "--phase")
                for arguments, _ in context.commands
                if "--phase" in arguments
            ]
            self.assertEqual(phases, ["precompute", "gpu", "report"])
            self.assertEqual(context.role_calls[0][0], "visual_judge")
            self.assertEqual(result.metrics["full.aesthetic_quality"], 50.0)
            self.assertEqual(result.metrics["full.dimension.quality"], 50.0)
            self.assertEqual(result.metrics["full.overall"], 50.0)
            self.assertEqual(result.metrics["navi.dimension.interaction"], 50.0)
            self.assertEqual(result.metrics["coverage"], 1 / 158)
            self.assertFalse(result.metadata["protocol_complete"])
            staged = (
                context.run_dir
                / "official"
                / "wbench"
                / "work_dirs"
                / "worldaakit"
            )
            self.assertTrue((staged / "videos" / "case_1_combined.mp4").is_file())
            for index in range(2):
                self.assertTrue(
                    (staged / "clips" / "case_1" / f"turn_{index}.mp4").is_file()
                )

    def test_protocol_completeness_depends_on_effective_metrics(self):
        for options, complete in (
            ({}, True),
            ({"metrics": "all"}, True),
            ({"metrics": list(WBench.dimensions)}, True),
            ({"metrics": ",".join(sorted(WBench.all_metrics))}, True),
            ({"metrics": "physical"}, False),
            ({"metrics": "all", "skip_visual_plausibility": True}, False),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                benchmark = WBench({**fixture(root), "split": "navi", **options})
                with patch.dict(benchmark.metadata["official_samples"], navi=1):
                    result, _ = self._evaluate_navi(benchmark, root)
                self.assertEqual(result.metrics["coverage"], 1.0)
                self.assertIs(result.metadata["protocol_complete"], complete)

    def test_clip_count_must_match_turn_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench({**fixture(root), "split": "navi"})
            cases = tuple(benchmark.cases(None))
            predictions = (
                prediction(
                    cases[0].id,
                    video=video(root / "combined.mp4"),
                    clips=(video(root / "turn_0.mp4"),),
                ),
            )
            with self.assertRaisesRegex(ValueError, "1 clips for 2 turns"):
                benchmark._stage(cases, predictions, root / "work")

    def test_visual_plausibility_shards_and_parallel_vlm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench(
                {
                    **fixture(root),
                    "split": "navi",
                    "gpus": [2, 3],
                    "parallel_vlm": True,
                }
            )
            result, context = self._evaluate_navi(benchmark, root)
            for arguments, _ in context.commands:
                self.assertEqual(FakeContext.flag(arguments, "--gpus"), "2,3")
            self.assertEqual(context.role_calls[0][0], "visual_judge")
            phases = [
                FakeContext.flag(arguments, "--phase")
                for arguments, _ in context.commands
                if "--phase" in arguments
            ]
            self.assertEqual(sorted(phases), ["gpu", "precompute", "report"])
            self.assertEqual(phases[-1], "report")
            self.assertEqual(result.metrics["full.overall"], 50.0)


class OfficialSemanticsTest(unittest.TestCase):
    def test_wbench_private_annotations_do_not_reach_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = fixture(root)
            path = Path(options["data"]) / "cases/case_1.json"
            record = read_json(path)
            record.update({"metric_list": ["scene_adherence"], "scene_adherence": {"visible_count": 2}})
            record["settings"].update({"subject_mask": "mask.png", "tracking_object": {"point": [3, 5]}})
            write_json(path, record)
            case = tuple(WBench(options).cases(None))[0]
            self.assertEqual(case.targets["annotations"].data, record)
            public = case.metadata["generation"]
            self.assertNotIn("metric_list", public)
            self.assertNotIn("scene_adherence", public)
            self.assertNotIn("subject_mask", public["settings"])
            self.assertNotIn("tracking_object", public["settings"])
            self.assertEqual(public["interactions"], record["interactions"])


class MetricSelectionTest(unittest.TestCase):
    def test_equivalent_metrics_share_the_evaluation_identity(self):
        from worldaakit._engine.cache import stage_contexts

        def contexts(metrics):
            options = {"metrics": metrics}
            runner = SimpleNamespace(benchmark=WBench(options), model_type=ModelAdapter)
            return stage_contexts(runner, {
                "model": {"id": "fixture"}, "benchmark": {"id": WBench.id}, "plan": {},
                "model_options": {}, "benchmark_options": options, "parameters": {},
            })

        listed = contexts(["quality", "scene_adherence"])
        self.assertEqual(listed, contexts("quality, scene_adherence"))
        partial = contexts("quality")
        self.assertEqual(listed["predict"], partial["predict"])
        self.assertNotEqual(listed["evaluate"], partial["evaluate"])

    def test_invalid_metrics_never_expand_to_all_or_drop_unknown_items(self):
        for value in ("qualty", "quality,causal_fidelty", "all,typo", "", "quality,", [], ["quality", 1]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "metrics"):
                WBench({"metrics": value})
        with self.assertRaisesRegex(ValueError, "no metrics"):
            WBench({"metrics": "visual_plausibility", "skip_visual_plausibility": True})

    def test_metric_list_and_csv_use_the_same_selection_and_official_argument(self):
        for raw in (["quality", "scene_adherence"], "quality, scene_adherence"):
            bench = WBench({"metrics": raw})
            self.assertEqual(bench._selected_metrics(), set(bench.dimensions["quality"]) | {"scene_adherence"})
            self.assertEqual(set(bench.scorers), {"vlm_judge"})
            self.assertEqual(bench.options["metrics"], "quality,scene_adherence")
        self.assertEqual(len(WBench()._selected_metrics()), 22)
        self.assertEqual(WBench()._selected_metrics(), WBench({"metrics": "all"})._selected_metrics())

    def test_skipped_metrics_do_not_require_unused_roles_or_weights(self):
        self.assertNotIn("visual_judge", WBench({"skip_visual_plausibility": True}).scorers)
        benchmark = WBench({"metrics": "scene_adherence"})
        self.assertEqual(set(benchmark.scorers), {"vlm_judge"})
        self.assertNotIn("{weights}", benchmark.runtime_for_run().assets)
        self.assertEqual(set(WBench({"metrics": "quality"}).scorers), set())
