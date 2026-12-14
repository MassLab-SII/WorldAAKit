from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.worldmodelbench import (
    WorldModelBenchI2V,
    WorldModelBenchT2V,
)
from worldaakit.contracts import Artifact, EvaluationResult
from worldaakit.io import read_json, write_json


def phyground_row(video, laws):
    return {
        "video": video,
        "SA": 4,
        "PTV": 3,
        "persistence": 2,
        "physical_laws": list(laws),
        "physical": {"laws": laws},
    }


class ScoreAggregationTest(unittest.TestCase):
    def test_worldmodelbench_responses_keep_sample_order_and_weighting(self):
        from worldaakit.benchmarks._backends.worldmodelbench.judge import judge_questions, score_responses

        rows = [{"first_frame": f"images/{i}.jpg", "text_instruction": "A ball falls."} for i in range(3)]
        templates = {
            "instruction": "Instruction: {instruction}",
            "physical_laws": "Physics: {physical_laws}",
            "common_sense": "Common: {common_sense}",
        }
        pool = {
            "instruction": None,
            "physical_laws": ["p1", "p2", "p3", "p4", "p5"],
            "common_sense": ["c1", "c2"],
        }
        questions = judge_questions(rows, templates=templates, question_pool=pool)
        self.assertEqual(len(questions), 24)
        self.assertEqual([index for index, _, _ in questions], [i for i in range(3) for _ in range(8)])
        instruction = {0: "Score: 3.", 1: "Score: 0", 2: "Score: 1."}
        common = {0: ["No", "Yes"], 1: ["No", "No"], 2: ["Yes", "No"]}
        physics = {0: ["No"] * 5, 1: ["No", "Yes", "No", "Yes", "No"], 2: ["Yes"] * 5}
        responses, cursor = [], {}
        for index, key, _ in questions:
            position = cursor.get((index, key), 0)
            cursor[(index, key)] = position + 1
            responses.append(instruction[index] if key == "instruction"
                             else common[index][position] if key == "common_sense" else physics[index][position])
        raw = score_responses(rows, questions, responses)
        self.assertEqual(list(raw["preds"]), ["0", "1", "2"])
        self.assertEqual(raw["accs"]["instruction"], [3, 0, 1])
        self.assertEqual(raw["accs"]["common_sense"], [True, False, True, True, False, True])
        for adapter in (WorldModelBenchT2V(), WorldModelBenchI2V()):
            metrics = adapter._metrics(raw, 3)
            self.assertAlmostEqual(metrics["instruction_following"], 4 / 3)
            self.assertAlmostEqual(metrics["common_sense.total"], 4 / 3)
            self.assertAlmostEqual(metrics["physics_adherence.total"], 8 / 3)
            self.assertAlmostEqual(metrics["total"], 16 / 3)
        with self.assertRaisesRegex(ValueError, "do not cover"):
            score_responses(rows, questions, responses[:-1])

    def test_worldmodelbench_rejects_incomplete_and_invalid_scores(self):
        raw = {
            "preds": {"video": {}},
            "accs": {
                "instruction": [3],
                "common_sense": [True, True],
                "physical_laws": [True] * 5,
            },
        }
        adapter = WorldModelBenchT2V()
        self.assertEqual(adapter._metrics(raw, 1)["total"], 10)
        for key, invalid in (
            ("instruction", 4),
            ("instruction", float("nan")),
            ("common_sense", 0.5),
            ("physical_laws", "1"),
        ):
            changed = copy.deepcopy(raw)
            changed["accs"][key][0] = invalid
            with self.subTest(key=key, invalid=invalid):
                with self.assertRaisesRegex(RuntimeError, "invalid scores"):
                    adapter._metrics(changed, 1)
        raw["accs"]["physical_laws"].pop()
        with self.assertRaisesRegex(RuntimeError, "invalid coverage"):
            adapter._metrics(raw, 1)

    def test_phyground_pools_law_pairs_instead_of_domain_or_video_means(self):
        raw = {
            "results": [
                phyground_row(
                    "solid",
                    {
                        "gravity": {"score": 1, "status": "scored"},
                        "inertia": {"score": 3, "status": "scored"},
                    },
                ),
                phyground_row("fluid", {"buoyancy": {"score": 5, "status": "scored"}}),
            ]
        }
        metrics = PhyGround()._summarize(raw, 2)
        self.assertEqual(metrics["general"], 3)
        self.assertEqual(metrics["solid_body"], 2)
        self.assertEqual(metrics["fluid"], 5)
        self.assertEqual(metrics["physics"], 3)
        self.assertEqual(metrics["overall"], 3)
        self.assertEqual(metrics["physics_coverage"], 1)

    def test_phyground_distinguishes_not_observed_from_failed(self):
        row = phyground_row(
            "video",
            {
                "gravity": {"score": 2, "status": "scored"},
                "shadow": {"score": None, "status": "not_observed"},
            },
        )
        metrics = PhyGround()._summarize({"results": [row]}, 1)
        self.assertEqual(metrics["physics"], 2)
        self.assertEqual(metrics["physics_coverage"], 0.5)
        self.assertNotIn("optical", metrics)
        # Full sample count does not turn an upstream not_observed into an error.
        full = {"results": [copy.deepcopy(row) for _ in range(250)]}
        self.assertEqual(PhyGround()._summarize(full, 250)["physics_coverage"], 0.5)
        row["physical"]["laws"]["shadow"]["status"] = "failed"
        with self.assertRaisesRegex(RuntimeError, "video/shadow"):
            PhyGround()._summarize({"results": [row]}, 1)

    def test_phyground_detects_omitted_requested_laws_and_invalid_scores(self):
        row = phyground_row("video", {"gravity": {"score": 3}})
        raw = {"results": [row], "expected_laws": {"video": ["gravity", "inertia"]}}
        with self.assertRaisesRegex(RuntimeError, "video/inertia"):
            PhyGround()._summarize(raw, 1)
        raw.pop("expected_laws")
        for invalid in (0, 6, True, float("inf"), float("nan")):
            for metric in ("SA", "gravity"):
                changed = copy.deepcopy(raw)
                if metric == "SA":
                    changed["results"][0][metric] = invalid
                else:
                    changed["results"][0]["physical"]["laws"][metric]["score"] = invalid
                with self.subTest(metric=metric, invalid=invalid):
                    with self.assertRaisesRegex(RuntimeError, "missing scores"):
                        PhyGround()._summarize(changed, 1)

    def test_phyground_excluded_pair_does_not_affect_score_or_coverage(self):
        row = phyground_row(
            "66RC-JlGagg_37_0to136",
            {
                "gravity": {"score": 3, "status": "scored"},
                "inertia": {"score": None, "status": "failed"},
            },
        )
        metrics = PhyGround()._summarize({"results": [row]}, 1)
        self.assertEqual(metrics["physics"], 3)
        self.assertEqual(metrics["physics_coverage"], 1)

    def test_general_score_recovery_preserves_strict_bare_metric_fallback(self):
        row = phyground_row("video", {"gravity": {"score": 3}})
        row["SA"] = None
        row["raw_response_general"] = '{"SA": "SA: 5"}'
        metrics = PhyGround()._summarize({"results": [row]}, 1)
        self.assertEqual(metrics["sa"], 5)
        row["raw_response_general"] = '{"SA": "Maybe SA: 5, or 2"}'
        with self.assertRaisesRegex(RuntimeError, "video/SA"):
            PhyGround()._summarize({"results": [row]}, 1)

    def test_cached_phyground_metrics_are_recomputed_without_modifying_raw(self):
        raw = {"results": [phyground_row("video", {"gravity": {"score": 3}})]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            write_json(path, raw)
            cached = EvaluationResult(
                metrics={"overall": 99},
                artifacts={"raw": Artifact.file("core.json", path)},
            )
            result = PhyGround().finalize_result(cached)
            self.assertEqual(result.metrics["overall"], 3)
            self.assertEqual(result.metadata["aggregation"]["scale"], "1-5")
            self.assertEqual(PhyGround().finalize_result(result), result)
            self.assertEqual(cached.metrics, {"overall": 99})
            self.assertEqual(read_json(path), raw)

    def test_cached_worldmodelbench_metrics_and_coverage_are_checked(self):
        raw = {
            "preds": {"video": {}},
            "accs": {
                "instruction": [3],
                "common_sense": [True, True],
                "physical_laws": [True] * 5,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            write_json(path, raw)
            cached = EvaluationResult(
                metrics={"total": 99, "coverage": 1 / 350},
                artifacts={"raw": Artifact.file("core.json", path)},
            )
            result = WorldModelBenchT2V().finalize_result(cached)
            self.assertEqual(result.metrics["total"], 10)
            self.assertEqual(result.metadata["aggregation"]["scale"], "0-10")
            raw["preds"] = {}
            write_json(path, raw)
            with self.assertRaisesRegex(RuntimeError, "invalid coverage"):
                WorldModelBenchT2V().finalize_result(cached)


if __name__ == "__main__":
    unittest.main()
