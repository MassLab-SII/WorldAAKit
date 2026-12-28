from __future__ import annotations

import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from registry_fixture import builtin_registry

from worldaakit.benchmarks._backends.vbench2._vendor._assets import ASSET_OPTIONS
from worldaakit.benchmarks.vbench2 import (
    AGGREGATE_METRICS,
    ALL_DIMENSIONS,
    VBench2,
    result_paths,
)
from worldaakit.io import read_json, write_json
from worldaakit.suite import load_suite

from .support import VBenchCase


class SamplingTest(VBenchCase):
    def evaluate_subset(self, root, testing, cases):
        seen = []

        def call(target, job, **kwargs):
            self.assertEqual(target, "worldaakit.benchmarks.vbench2:score_job")
            assigned = read_json(job["manifest"])
            seen.extend(job["dimensions"])
            result = {}
            for dimension in job["dimensions"]:
                values = [
                    {"video_path": p, "video_results": 0.5}
                    for p in result_paths(assigned, dimension)
                ]
                result[dimension] = [0.5, values]
            write_json(job["output"], result)
            return read_json(job["output"])

        result = testing.evaluate(
            cases,
            self.predictions(root, cases),
            SimpleNamespace(run_dir=root / "run", call=call),
        )
        return result, set(seen)

    def test_all_dimensions_use_one_or_twenty_reproducible_samples(self):
        self.assertIs(builtin_registry().benchmark("vbench2"), VBench2)
        with tempfile.TemporaryDirectory() as directory:
            bench, cases = self.fixture(Path(directory))
            self.assertEqual(len(cases), 57)
            self.assertEqual(cases, list(bench.cases(None)))
            groups = defaultdict(list)
            for c in cases:
                groups[c.metadata["official_index"]].append(c.parameters["seed"])
            self.assertEqual(Counter(map(len, groups.values())), {1: 17, 20: 2})
            self.assertTrue(all(len(v) == len(set(v)) for v in groups.values()))
            self.assertTrue(all(v == [42] for v in groups.values() if len(v) == 1))
            self.assertEqual(
                list(VBench2({**bench.options, "limit": 8}).cases(None)), cases[:8]
            )
            with self.assertRaisesRegex(ValueError, "cuts a Diversity prompt group"):
                list(VBench2({**bench.options, "limit": 18}).cases(None))
            for count in (1, 0, True, 1.5, "20"):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    list(
                        VBench2(
                            {**bench.options, "diversity_samples_per_prompt": count}
                        ).cases(None)
                    )

    def test_suite_test_mode_covers_all_dimensions_and_preserves_full_run_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench, _ = self.fixture(root)
            manifest = root / "vbench2/VBench2_full_info.json"
            rows = read_json(manifest)
            rows += [
                {"prompt_en": f"second {d}", "dimension": [d]}
                for d in ALL_DIMENSIONS
                if d != "Diversity"
            ]
            write_json(manifest, rows)
            config_path = root / "suite.json"
            write_json(
                config_path,
                {
                    "models": ["mock"],
                    "benchmarks": [
                        {"id": "vbench2", "options": bench.options},
                        {"id": "mock", "options": {"limit": 100}},
                    ],
                },
            )
            config = load_suite(config_path, test_mode=True)
            options = config.runs[0].benchmark.options
            self.assertTrue(options["test_mode"])
            self.assertNotIn("limit", options)
            self.assertEqual(config.runs[1].benchmark.options["limit"], 8)
            self.assertNotIn(
                "test_mode", load_suite(config_path).runs[0].benchmark.options
            )
            testing = VBench2(options)
            cases = list(testing.cases(None))
            self.assertEqual(len(cases), 37)
            counts = Counter(c.metadata["record"]["dimension"][0] for c in cases)
            self.assertEqual(set(counts), set(ALL_DIMENSIONS))
            self.assertEqual(counts.pop("Diversity"), 20)
            self.assertEqual(set(counts.values()), {1})
            full = {c.id: c for c in bench.cases(None)}
            self.assertEqual(cases, [full[c.id] for c in cases])
            self.assertEqual(cases, list(testing.cases(None)))
            with self.assertRaisesRegex(ValueError, "requires 37 videos"):
                list(VBench2({**options, "limit": 8}).cases(None))

            result, seen = self.evaluate_subset(root, testing, cases)
            self.assertEqual(seen, set(ALL_DIMENSIONS))
            self.assertEqual(
                set(result.metrics), set(ALL_DIMENSIONS) | set(AGGREGATE_METRICS)
            )
            self.assertEqual(result.metrics["Total_Score"], 0.5)
            self.assertTrue(result.metadata["test_mode"])
            self.assertEqual(result.metadata["samples"], 37)
            self.assertEqual(result.metadata["scoring_units"]["Diversity"], 1)
            self.assertFalse(result.metadata["protocol_complete"])

    def test_test_subset_keeps_diversity_group_when_full_mode_repeats_other_dimensions(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            bench, _ = self.fixture(Path(directory))
            options = {**bench.options, "samples_per_prompt": 3}
            full = {c.id: c for c in VBench2(options).cases(None)}
            cases = list(VBench2(VBench2.test_options(options)).cases(None))
            self.assertEqual(len(cases), 37)
            self.assertEqual(cases, [full[c.id] for c in cases])
            self.assertTrue(
                all(
                    c.metadata["sample_index"] == 0
                    for c in cases
                    if c.metadata["record"]["dimension"] != ["Diversity"]
                )
            )

    def test_test_subset_without_diversity_scores_seventeen_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench, full = self.fixture(root)
            options = VBench2.test_options(
                {**bench.options, "test_diversity": False, "limit": 17}
            )
            testing = VBench2(options)
            cases = list(testing.cases(None))
            expected = set(ALL_DIMENSIONS) - {"Diversity"}
            self.assertEqual(len(cases), 17)
            self.assertEqual(
                Counter(c.metadata["record"]["dimension"][0] for c in cases),
                dict.fromkeys(expected, 1),
            )
            full_by_id = {c.id: c for c in full}
            self.assertEqual(cases, [full_by_id[c.id] for c in cases])
            self.assertEqual(testing.option_schema()["test_diversity"].scope, "cases")
            self.assertEqual(set(testing.scoring_dimensions), expected)
            result, seen = self.evaluate_subset(root, testing, cases)
            self.assertEqual(seen, expected)
            self.assertEqual(result.metadata["samples"], 17)
            self.assertNotIn("Diversity", result.metrics)
            self.assertNotIn("Creativity_Score", result.metrics)
            self.assertNotIn("Total_Score", result.metrics)
            self.assertEqual(
                result.metadata["aggregation"]["missing_dimensions"], ["Diversity"]
            )
            self.assertEqual(result.metadata["aggregation"]["scope"], "test_subset")
            self.assertEqual(len(list(bench.cases(None))), len(full))
            with self.assertRaisesRegex(ValueError, "requires 17 videos"):
                list(VBench2({**options, "limit": 8}).cases(None))

    def test_test_subset_without_diversity_preserves_full_run_repeated_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            bench, _ = self.fixture(Path(directory))
            options = {**bench.options, "samples_per_prompt": 3}
            full = {c.id: c for c in VBench2(options).cases(None)}
            testing = VBench2(
                VBench2.test_options({**options, "test_diversity": False})
            )
            cases = list(testing.cases(None))
            self.assertEqual(len(cases), 17)
            self.assertEqual(cases, [full[c.id] for c in cases])
            self.assertTrue(all(c.metadata["sample_index"] == 0 for c in cases))

    @patch.dict(os.environ, {"WORLDAAKIT_MODELS": ""})
    def test_disabled_test_diversity_does_not_require_vgg19(self):
        assets = {
            key: f"/fixture/{key}"
            for key in ASSET_OPTIONS
            if key != "vgg19_checkpoint"
        }
        options = {"data": "/fixture/data", "test_diversity": False, "vgg19_checkpoint": None, **assets}
        testing = VBench2(VBench2.test_options(options))
        requirements = testing.requirements_for_run()
        checks = requirements[testing.runtime_id]["python_checks"]
        self.assertNotIn("Diversity", "\n".join(checks))
        with self.assertRaisesRegex(ValueError, "requires vgg19_checkpoint"):
            VBench2(options).requirements_for_run()
