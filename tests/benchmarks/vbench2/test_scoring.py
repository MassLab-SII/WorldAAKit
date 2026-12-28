from __future__ import annotations

import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from worldaakit.benchmarks.vbench2 import (
    ALL_DIMENSIONS,
    CATEGORY_DIMENSIONS,
    VBench2,
    aggregate_scores,
    dimension_mean,
    result_paths,
    score_dimension,
)
from worldaakit.contracts import EvaluationResult
from worldaakit.io import read_json, write_json

from .support import VBenchCase


class ScoringTest(VBenchCase):
    def test_prompt_groups_stay_together_and_invalid_scores_remain_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench, cases = self.fixture(root)
            seen = []

            def call(target, job, **kwargs):
                self.assertEqual(target, "worldaakit.benchmarks.vbench2:score_job")
                rows = read_json(job["manifest"])
                result = {}
                for dim in job["dimensions"]:
                    if dim == "Diversity":
                        for row in rows:
                            if row["dimension"] == [dim]:
                                self.assertEqual(len(row["video_list"]), 20)
                                seen.append(row["prompt_en"])
                    values = [
                        {
                            "video_path": p,
                            "video_results": -1 if dim == "Human_Identity" else 0.5,
                        }
                        for p in result_paths(rows, dim)
                    ]
                    if dim == "Diversity":
                        for value in values:
                            value["temporal_alignment"] = {
                                "method": "uniform_to_shortest", "target_frames": 121,
                                "original_frame_counts": [121, 241] * 10,
                            }
                    result[dim] = [dimension_mean(dim, values), values]
                write_json(job["output"], result)
                return read_json(job["output"])

            result = bench.evaluate(
                cases,
                self.predictions(root, cases),
                SimpleNamespace(run_dir=root / "run", call=call),
            )
            self.assertEqual(sorted(seen), ["diversity 0", "diversity 1"])
            self.assertEqual(result.metrics["Diversity"], 0.5)
            self.assertEqual(result.metadata["scoring_units"]["Diversity"], 2)
            self.assertEqual(result.metadata["samples"], 57)
            self.assertEqual(result.metadata["generations_per_prompt"]["Diversity"], 20)
            self.assertEqual(len(result.metadata["diversity_temporal_alignment"]), 2)
            self.assertTrue(all(
                record["method"] == "uniform_to_shortest" and record["target_frames"] == 121
                for record in result.metadata["diversity_temporal_alignment"]
            ))
            self.assertNotIn("Human_Identity", result.metrics)
            self.assertIn("Human_Identity", result.metadata["unscored_dimensions"])
            self.assertNotIn("Total_Score", result.metrics)
            self.assertEqual(
                result.metadata["aggregation"]["missing_dimensions"], ["Human_Identity"]
            )
            self.assertFalse(result.metadata["protocol_complete"])
            self.assertEqual(
                len(read_json(root / "run/official/vbench2/subset.json")), 19
            )

    def test_incomplete_diversity_group_is_excluded_while_complete_groups_still_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench, cases = self.fixture(root)
            groups = defaultdict(list)
            for case in cases:
                if case.metadata["record"]["dimension"] == ["Diversity"]:
                    groups[case.metadata["official_index"]].append(case.id)
            first, second = groups.values()
            unavailable = set(first[:2])
            excluded = bench.scoring_exclusions(cases, unavailable)
            self.assertEqual(set(excluded), set(first[2:]))
            self.assertTrue(all(first[0] in reason and first[1] in reason for reason in excluded.values()))
            selected = [case for case in cases if case.id not in unavailable | set(excluded)]
            self.assertEqual(len(selected), 37)

            def call(target, job, **kwargs):
                self.assertEqual(target, "worldaakit.benchmarks.vbench2:score_job")
                rows = read_json(job["manifest"])
                for row in rows:
                    if row["dimension"] == ["Diversity"]:
                        self.assertEqual(len(row["video_list"]), len(second))
                write_json(job["output"], {
                    dim: [0.5, [{"video_path": path, "video_results": 0.5}
                                for path in result_paths(rows, dim)]]
                    for dim in job["dimensions"]
                })
                return read_json(job["output"])

            result = bench.evaluate(selected, self.predictions(root, selected),
                                    SimpleNamespace(run_dir=root / "run", call=call))
            self.assertEqual(result.metrics["Diversity"], 0.5)
            self.assertEqual(result.metadata["scoring_units"]["Diversity"], 1)
            self.assertEqual(result.metadata["generations_per_prompt"]["Diversity"], 20)
            self.assertFalse(bench.scoring_exclusions(cases, set()))

    def test_diversity_rejects_incomplete_groups_and_missing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench, cases = self.fixture(root)
            incomplete = cases[:-1]
            with self.assertRaisesRegex(ValueError, "complete prompt groups"):
                bench.evaluate(
                    incomplete,
                    self.predictions(root, incomplete),
                    SimpleNamespace(run_dir=root / "bad"),
                )

            def call(target, job, **kwargs):
                self.assertEqual(target, "worldaakit.benchmarks.vbench2:score_job")
                rows = read_json(job["manifest"])
                result = {}
                for d in job["dimensions"]:
                    values = [
                        {"video_path": p, "video_results": 0.5}
                        for p in result_paths(rows, d)
                    ]
                    result[d] = [0.5, values[:-1] if d == "Diversity" else values]
                write_json(job["output"], result)
                return read_json(job["output"])

            with self.assertRaisesRegex(RuntimeError, "cover the requested subset"):
                bench.evaluate(
                    cases,
                    self.predictions(root, cases),
                    SimpleNamespace(run_dir=root / "partial", call=call),
                )

    def test_filtered_aggregation_and_global_motion_order_threshold(self):
        def rows(values):
            return [{"video_results": v} for v in values]

        self.assertEqual(
            dimension_mean("Human_Identity", rows([-1, 0.2, 0.8, 0.5])), 0.5
        )
        self.assertIsNone(dimension_mean("Multi-View_Consistency", rows([-1, -1])))
        self.assertEqual(
            dimension_mean("Motion_Order_Understanding", rows([-1] * 10 + [1])), 0
        )
        self.assertEqual(
            dimension_mean("Motion_Order_Understanding", rows([-1] * 9 + [1])), 1
        )

    def test_total_equally_weights_categories_instead_of_eighteen_dimensions(self):
        category_values = (1.0, 0.0, 0.5, 0.25, 0.75)
        dimensions = {
            d: score
            for names, score in zip(
                CATEGORY_DIMENSIONS.values(), category_values, strict=True
            )
            for d in names
        }
        self.assertEqual(set(dimensions), set(ALL_DIMENSIONS))
        scores = aggregate_scores(dimensions)
        self.assertEqual(scores["Total_Score"], 0.5)
        self.assertNotAlmostEqual(scores["Total_Score"], sum(dimensions.values()) / 18)
        for category, expected in zip(
            CATEGORY_DIMENSIONS, category_values, strict=True
        ):
            self.assertEqual(scores[category], expected)
        for value in (0.0, 1.0):
            self.assertEqual(
                aggregate_scores(dict.fromkeys(ALL_DIMENSIONS, value))["Total_Score"],
                value,
            )

    def test_cached_result_finalization_is_idempotent_and_does_not_fill_missing_scores(
        self,
    ):
        bench = VBench2({"test_mode": True})
        original = EvaluationResult(
            metrics=dict.fromkeys(ALL_DIMENSIONS, 0.123456789),
            metadata={"test_mode": True, "protocol_complete": False},
        )
        finalized = bench.finalize_result(original)
        self.assertEqual(finalized, bench.finalize_result(finalized))
        self.assertAlmostEqual(finalized.metrics["Total_Score"], 0.123456789, places=12)
        self.assertTrue(finalized.metadata["aggregation"]["complete"])
        self.assertEqual(finalized.metadata["aggregation"]["scope"], "test_subset")
        self.assertFalse(finalized.metadata["protocol_complete"])
        incomplete = dict(finalized.metrics)
        incomplete.pop("Human_Identity")
        result = bench.finalize_result(EvaluationResult(metrics=incomplete))
        self.assertNotIn("Total_Score", result.metrics)
        self.assertNotIn("Human_Fidelity_Score", result.metrics)
        self.assertEqual(
            result.metadata["aggregation"]["missing_dimensions"], ["Human_Identity"]
        )
        self.assertEqual(len(set(result.metrics) & set(CATEGORY_DIMENSIONS)), 4)
        for invalid in (float("nan"), float("inf"), True):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "finite and numeric"),
            ):
                aggregate_scores({**original.metrics, "Composition": invalid})

    def test_hyphenated_dispatch_restores_decoder_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            write_json(
                manifest,
                [
                    {
                        "dimension": ["Multi-View_Consistency"],
                        "video_list": ["/tmp/a.mp4"],
                    }
                ],
            )
            compute = MagicMock(
                return_value=(0.5, [{"video_path": "/tmp/a.mp4", "video_results": 0.5}])
            )
            bridge = MagicMock()
            modules = {
                "torch": SimpleNamespace(device=lambda d: d, cuda=MagicMock()),
                "decord": SimpleNamespace(bridge=bridge),
                "worldaakit.benchmarks._backends.vbench2._vendor.multi_view_consistency": SimpleNamespace(
                    compute_multi_view_consistency=compute
                ),
            }
            with patch.dict(sys.modules, modules):
                result = score_dimension(
                    {"manifest": str(manifest), "raft_checkpoint": "/weights/raft.pth"},
                    "Multi-View_Consistency",
                )
            self.assertEqual(result[0], 0.5)
            self.assertEqual(
                [c.args[0] for c in bridge.set_bridge.call_args_list],
                ["torch", "native"],
            )
            self.assertEqual(
                compute.call_args.args[2]["raft_checkpoint"], "/weights/raft.pth"
            )
