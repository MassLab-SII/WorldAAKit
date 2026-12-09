from __future__ import annotations

import ast
import importlib
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from worldaakit.benchmarks.vbench2 import (
    ALL_DIMENSIONS,
    AGGREGATE_METRICS,
    CATEGORY_DIMENSIONS,
    VBench2,
    aggregate_scores,
    dimension_mean,
    result_paths,
    score_dimension,
)
from worldaakit.benchmarks._backends.vbench2._vendor._models import (
    INSTANCE_MODEL_ID,
    INSTANCE_MODEL_TYPE,
    INSTANCE_SYSTEM,
    INSTANCE_TEMPLATE,
    instance_assets,
)
from worldaakit.benchmarks._backends.vbench2._vendor._assets import ASSET_OPTIONS
from worldaakit.contracts import Artifact, ArtifactBundle, EvaluationResult
from worldaakit.io import read_json, write_json
from worldaakit.registry import Registry
from worldaakit.suite import load_suite


class VBenchFullTest(unittest.TestCase):
    def fixture(self, root):
        rows = [
            {"prompt_en": "shared text", "dimension": [d]}
            for d in ALL_DIMENSIONS
            if d != "Diversity"
        ]
        rows += [
            {"prompt_en": f"diversity {i}", "dimension": ["Diversity"]}
            for i in range(2)
        ]
        write_json(root / "vbench2/VBench2_full_info.json", rows)
        bench = VBench2(
            {
                "data": str(root),
                "prompt_variant": "raw",
                "samples_per_prompt": 1,
                "diversity_samples_per_prompt": 20,
                "seed": 42,
                "gpu": "0,1,2,3,4,5,6,7",
            }
        )
        return bench, list(bench.cases(None))

    def predictions(self, root, cases):
        result = []
        for case in cases:
            source = root / f"{case.id}.mp4"
            source.write_bytes(b"fixture")
            result.append(
                ArtifactBundle(
                    case_id=case.id,
                    outputs={"video": Artifact.file("core.video", source)},
                )
            )
        return result

    def test_all_dimensions_use_one_or_twenty_reproducible_samples(self):
        self.assertIs(Registry.discover(strict=True).benchmark("vbench2"), VBench2)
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
            self.assertEqual(set(seen), set(ALL_DIMENSIONS))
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
            seen = []

            def call(target, job, **kwargs):
                self.assertEqual(target, "worldaakit.benchmarks.vbench2:score_job")
                rows = read_json(job["manifest"])
                seen.extend(job["dimensions"])
                write_json(
                    job["output"],
                    {
                        d: [
                            0.5,
                            [
                                {"video_path": p, "video_results": 0.5}
                                for p in result_paths(rows, d)
                            ],
                        ]
                        for d in job["dimensions"]
                    },
                )
                return read_json(job["output"])

            result = testing.evaluate(
                cases,
                self.predictions(root, cases),
                SimpleNamespace(run_dir=root / "run", call=call),
            )
            self.assertEqual(set(seen), expected)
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

    @patch.dict(os.environ, {"WORLDAAKIT_MODELS": ""})
    def test_instance_preflight_accepts_explicit_base_or_model_root(self):
        assets = {
            key: f"/fixture/{key}"
            for key in ASSET_OPTIONS
            if key not in {"instance_base", "instance_model_root"}
        }
        for override in (
            {"instance_base": "/fixture/base"},
            {"instance_model_root": "/fixture/models"},
            {"instance_base": "/fixture/base", "instance_model_root": "/unused"},
        ):
            with self.subTest(override=override):
                bench = VBench2({"data": "/fixture/data", **assets, **override})
                requirements = bench.requirements_for_run()
                paths = next(value for key, value in requirements.items() if key.startswith("assets-"))["paths"]
                expected = override.get("instance_base") or override[
                    "instance_model_root"
                ]
                self.assertIn(expected, paths)
                self.assertNotIn("/unused", paths)
        default = VBench2({"data": "/fixture/data", **assets})
        self.assertEqual(default.path("instance_model_root"), Path.cwd() / "worldaakit_models")
        with self.assertRaisesRegex(ValueError, "requires instance_model_root"):
            VBench2({"data": "/fixture/data", "instance_model_root": None, **assets}).requirements_for_run()

    def test_instance_assets_use_official_base_without_training_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "adapter"
            write_json(adapter / "default/adapter_config.json", {})
            (adapter / "default/adapter_model.safetensors").write_bytes(b"adapter")
            base = root / "models" / INSTANCE_MODEL_ID
            write_json(base / "config.json", {})
            (base / "model.safetensors").write_bytes(b"weights")
            options = {
                "instance_adapter": str(adapter),
                "instance_model_root": str(root / "models"),
            }
            self.assertEqual(
                instance_assets(options), (adapter.resolve(), base.resolve())
            )
            # Legacy training metadata cannot override the benchmark's judge.
            (adapter / "args.json").write_text("obsolete, invalid training metadata")
            self.assertEqual(
                instance_assets(options), (adapter.resolve(), base.resolve())
            )
            self.assertEqual(
                instance_assets(
                    {"instance_adapter": str(adapter), "instance_base": str(base)}
                ),
                (adapter.resolve(), base.resolve()),
            )
            config = adapter / "default/adapter_config.json"
            config.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "adapter config"):
                instance_assets(options)
            write_json(config, {})
            (base / "model.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                instance_assets(options)

    def test_instance_missing_weight_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "adapter weights missing"):
                instance_assets({"instance_adapter": directory})
        with self.assertRaisesRegex(ValueError, "adapter directory"):
            instance_assets({})

    def test_diversity_gram_precomputation_preserves_official_loss(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is unavailable")

        path = (
            Path(__file__).parents[2]
            / "src/worldaakit/benchmarks/_backends/vbench2/_vendor/diversity.py"
        )
        functions = [
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef)
            and n.name in {"gram_matrix", "content_loss", "style_loss", "evaluate"}
        ]
        ns = {"torch": torch}
        exec(
            compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns
        )
        generator = torch.Generator().manual_seed(42)
        style = [
            [torch.rand((3, c, 4, 4), generator=generator) for c in (2, 3, 4, 5, 6)]
            for _ in range(3)
        ]
        content = [torch.rand((3, 7, 2, 2), generator=generator) for _ in range(3)]
        grams = [[ns["gram_matrix"](layer) for layer in video] for video in style]
        expected_style = (
            sum(
                torch.mean(
                    torch.abs(
                        ns["gram_matrix"](style[i][k]) - ns["gram_matrix"](style[j][k])
                    )
                )
                for i in range(3)
                for j in range(i + 1, 3)
                for k in range(5)
            )
            / 15
        )
        expected_content = (
            sum(
                torch.mean(torch.abs(content[i] - content[j]))
                for i in range(3)
                for j in range(i + 1, 3)
            )
            / 3
        )
        torch.testing.assert_close(
            ns["evaluate"](grams, content)[2],
            (expected_content + 1000 * expected_style) / 2 / 17.712,
        )

    def diversity_functions(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is unavailable")
        path = Path(__file__).parents[2] / "src/worldaakit/benchmarks/_backends/vbench2/_vendor/diversity.py"
        names = {"align_temporal_features", "content_loss", "style_loss", "evaluate", "Diversity"}
        functions = [node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {"torch": torch, "tqdm": lambda values: values}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        return torch, namespace

    def test_diversity_aligns_121_and_241_frames_over_the_full_video(self):
        torch, functions = self.diversity_functions()
        counts = [121, 241, 181]
        generator = torch.Generator().manual_seed(42)
        content = [torch.rand((n, 2, 2, 2), generator=generator) for n in counts]
        style = [[torch.rand((n, 2, 2), generator=generator) for _ in range(5)] for n in counts]
        with self.assertRaises(RuntimeError):
            functions["evaluate"](style, content)
        aligned_style, aligned_content, record = functions["align_temporal_features"](style, content)
        self.assertEqual(record, {
            "method": "uniform_to_shortest", "target_frames": 121,
            "original_frame_counts": counts,
        })
        expected_content, expected_style = [], []
        for i, n in enumerate(counts):
            indices = torch.linspace(0, n - 1, 121).round().long()
            expected_content.append(content[i][indices])
            expected_style.append([layer[indices] for layer in style[i]])
            torch.testing.assert_close(aligned_content[i], expected_content[i])
            torch.testing.assert_close(aligned_content[i][-1], content[i][-1])
            for actual, expected in zip(aligned_style[i], expected_style[i]):
                torch.testing.assert_close(actual, expected)
        # The original pairwise metric sees the same explicitly sampled tensors.
        for actual, expected in zip(
            functions["evaluate"](aligned_style, aligned_content),
            functions["evaluate"](expected_style, expected_content),
        ):
            torch.testing.assert_close(actual, expected)
        self.assertEqual([item.shape[0] for item in content], counts)

    def test_diversity_equal_lengths_keep_all_features_and_zero_frames_fail(self):
        torch, functions = self.diversity_functions()
        content = [torch.ones(3, 2, 2, 2), torch.zeros(3, 2, 2, 2)]
        style = [[torch.ones(3, 2, 2) * i for _ in range(5)] for i in range(2)]
        aligned_style, aligned_content, record = functions["align_temporal_features"](style, content)
        self.assertIs(aligned_style, style)
        self.assertIs(aligned_content, content)
        self.assertIsNone(record)
        with self.assertRaisesRegex(ValueError, "decoded frame"):
            functions["align_temporal_features"](style, [torch.empty(0, 2, 2, 2), content[0]])

    def test_diversity_variable_length_group_emits_alignment_provenance(self):
        torch, functions = self.diversity_functions()
        paths = [f"video-{i}.mp4" for i in range(20)]
        counts = [121 if i % 2 else 241 for i in range(20)]
        frames = {
            path: list((torch.arange(n, dtype=torch.float32) / n).reshape(n, 1, 1, 1).split(1))
            for path, n in zip(paths, counts)
        }
        functions["get_frames"] = lambda path: frames[path]

        def model(batch):
            return [batch * (i + 1) for i in range(6)]

        with patch.object(torch.cuda, "empty_cache"):
            score, rows = functions["Diversity"]([{"video_list": paths}], model, "cpu")
        self.assertEqual(len(rows), 1)
        self.assertTrue(torch.isfinite(score))
        self.assertGreaterEqual(rows[0]["video_results"], 0)
        self.assertLessEqual(rows[0]["video_results"], 1)
        self.assertEqual(rows[0]["temporal_alignment"], {
            "method": "uniform_to_shortest", "target_frames": 121,
            "original_frame_counts": counts, "video_paths": paths,
        })

    def test_instance_inference_failure_is_not_a_perfect_score(self):
        name = "worldaakit.benchmarks._backends.vbench2._vendor.instance_preservation"
        engine = SimpleNamespace(
            infer=MagicMock(side_effect=RuntimeError("judge failed"))
        )
        load_model = MagicMock(return_value=("model", "tokenizer"))
        load_template = MagicMock(return_value="template")
        request_config = MagicMock()
        infer_request = MagicMock()
        modules = {
            "cv2": SimpleNamespace(),
            "worldaakit.benchmarks._backends.vbench2._vendor.utils": SimpleNamespace(
                load_dimension_info=lambda *args: (["video.mp4"], [])
            ),
            "swift.llm": SimpleNamespace(
                PtEngine=SimpleNamespace(from_model_template=lambda *args: engine),
                RequestConfig=request_config,
                InferRequest=infer_request,
                get_model_tokenizer=load_model,
                get_template=load_template,
            ),
            "swift.tuners": SimpleNamespace(
                Swift=SimpleNamespace(from_pretrained=lambda *args: None)
            ),
        }
        with patch.dict(sys.modules, modules):
            sys.modules.pop(name, None)
            try:
                module = importlib.import_module(name)
                with (
                    patch.object(
                        module,
                        "instance_assets",
                        return_value=(Path("adapter"), Path("base")),
                    ),
                    patch.object(
                        module, "split_video", return_value=iter([Path("clip.mp4")])
                    ),
                    self.assertRaisesRegex(RuntimeError, "judge failed"),
                ):
                    module.compute_instance_preservation("manifest", "cuda", {})
                load_model.assert_called_once_with(
                    "base", model_type=INSTANCE_MODEL_TYPE
                )
                load_template.assert_called_once_with(
                    INSTANCE_TEMPLATE, "tokenizer", INSTANCE_SYSTEM
                )
                request_config.assert_called_once_with(max_tokens=512, temperature=0)
                self.assertEqual(
                    infer_request.call_args.kwargs["messages"][0]["content"],
                    INSTANCE_SYSTEM,
                )
                # The same loader handles valid scores with no BaseArguments API.
                for answer, score in (("B", 1.0), ("A", 0.0)):
                    engine.infer.side_effect = None
                    engine.infer.return_value = [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(message=SimpleNamespace(content=answer))
                            ]
                        )
                    ]
                    with (
                        patch.object(
                            module, "split_video", return_value=iter([Path("clip.mp4")])
                        ),
                        patch.object(
                            module,
                            "instance_assets",
                            return_value=(Path("adapter"), Path("base")),
                        ),
                    ):
                        result = module.compute_instance_preservation(
                            "manifest", "cuda", {}
                        )
                    self.assertEqual(
                        result,
                        (score, [{"video_path": "video.mp4", "video_results": score}]),
                    )
            finally:
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
