from __future__ import annotations

import json
import re
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from model_fixtures import as_request
from unittest.mock import MagicMock, patch

from worldaakit.benchmarks._backends.vbench2._vendor._assets import ASSET_OPTIONS
from worldaakit.benchmarks.vbench2 import ALL_DIMENSIONS, VBench2, vbench_metric
from worldaakit.models.cosmos3 import generation_kwargs
from worldaakit.models.cosmos3 import Cosmos3Nano
from worldaakit._engine.cache import stage_contexts
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import load_suite
from worldaakit.registry import Registry
from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.worldmodelbench import WorldModelBenchT2V
from worldaakit.benchmarks._backends.worldmodelbench.judge import score_videos
from worldaakit._engine.planner import bind
from worldaakit.io import write_json


class SmokeTest(unittest.TestCase):
    def test_public_examples_bind_and_preserve_parameters_in_test_mode(self):
        examples = Path(__file__).parents[2] / "examples"
        registry = Registry.discover(strict=True)
        for filename, benchmark_ids in (
            ("worldmodelbench/worldmodelbench_wan2.2-5b.yaml", ["worldmodelbench-t2v", "worldmodelbench-i2v"]),
            ("phyground/phyground_wan2.2-5b.yaml", ["phyground"]),
            ("vbench2/vbench2_wan2.2-5b.yaml", ["vbench2"]),
        ):
            with self.subTest(config=filename):
                full = load_suite(examples / filename)
                small = load_suite(examples / filename, test_mode=True)
                self.assertTrue(small.test_mode)
                self.assertEqual([run.benchmark.id for run in full.runs], benchmark_ids)
                for full_run, test_run in zip(full.runs, small.runs):
                    self.assertEqual(full_run.model, test_run.model)
                    self.assertNotIn("limit", full_run.benchmark.options)
                    self.assertNotIn("repo", full_run.benchmark.options)
                    if full_run.benchmark.id == "vbench2":
                        self.assertTrue(test_run.benchmark.options["test_mode"])
                        self.assertNotIn("limit", test_run.benchmark.options)
                    else:
                        self.assertEqual(test_run.benchmark.options["limit"], 8)
                    binding = bind(
                        registry.model(full_run.model.id).spec(),
                        registry.benchmark(full_run.benchmark.id).spec(),
                        endpoint=full_run.model.endpoint,
                    )
                    self.assertEqual(binding.endpoint, full_run.model.endpoint)

    def test_cosmos_passes_correct_modality_and_seed_independent_controls(self):
        base = {
            "inputs": {"prompt": {"data": "test prompt", "uri": None}},
            "parameters": {"frames": 81, "fps": 16, "steps": 35},
        }
        image = generation_kwargs(as_request({**base, "endpoint": "t2i"}))
        self.assertEqual(image["num_frames"], 1)
        self.assertEqual(image["prompt"], "test prompt")
        video = generation_kwargs(as_request({**base, "endpoint": "t2v"}))
        self.assertEqual(video["num_frames"], 81)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            generation_kwargs(as_request({**base, "endpoint": "i2v"}))

    def test_cosmos_runtime_checks_work_without_guardrail_unless_enabled(self):
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
            "accelerate": SimpleNamespace(),
            "imageio": SimpleNamespace(),
            "imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: "/ffmpeg"),
            "diffusers": SimpleNamespace(
                Cosmos3OmniPipeline=object, UniPCMultistepScheduler=object
            ),
            "cosmos_guardrail": None,
        }
        for options in (
            {},
            {"enable_safety_checker": False},
            {"enable_safety_checker": True},
        ):
            with self.subTest(options=options), patch.dict(sys.modules, modules):
                model = Cosmos3Nano({"checkpoint": "/models/cosmos3", **options})
                checks = model.requirements_for_run()[model.runtime_id]["python_checks"]
                if options.get("enable_safety_checker", False):
                    with self.assertRaisesRegex(
                        ModuleNotFoundError, "cosmos_guardrail"
                    ):
                        for check in checks:
                            exec(check, {})
                else:
                    for check in checks:
                        exec(check, {})

    def test_cosmos_worker_passes_default_and_explicit_checker_options(self):
        for options, enabled in (
            ({}, False),
            ({"enable_safety_checker": False}, False),
            ({"enable_safety_checker": True}, True),
        ):
            pipeline = MagicMock()
            modules = {
                "torch": SimpleNamespace(cuda=MagicMock(), bfloat16="bf16"),
                "PIL": SimpleNamespace(Image=MagicMock()),
                "diffusers": SimpleNamespace(
                    Cosmos3OmniPipeline=pipeline,
                    UniPCMultistepScheduler=MagicMock(),
                ),
                "diffusers.utils": SimpleNamespace(export_to_video=MagicMock()),
                "cosmos_guardrail": None,
            }
            with (
                self.subTest(options=options),
                patch.dict(sys.modules, modules),
            ):
                Cosmos3Nano({"checkpoint": "/models/cosmos3", **options})._load_generator(
                    as_request({"endpoint": "t2v", "inputs": {"prompt": {"data": "prompt"}}}))
                kwargs = pipeline.from_pretrained.call_args.kwargs
                self.assertIs(kwargs["enable_safety_checker"], enabled)
                self.assertIs(kwargs["local_files_only"], True)

    def test_cosmos_checker_default_is_code_and_explicit_choice_is_identity(self):
        runner = EvaluationRunner(
            model="cosmos3-nano",
            benchmark="worldmodelbench-t2v",
            endpoint="t2v",
            model_options={"checkpoint": "/models/cosmos3"},
            registry=Registry.discover(strict=True),
        )
        # Defaults belong to the adapter version; identity records configured options.
        self.assertIs(runner.model.options["enable_safety_checker"], False)
        self.assertNotIn("enable_safety_checker", runner.model_options)
        provenance = {
            "model": runner.model_spec.to_dict(),
            "benchmark": runner.benchmark_spec.to_dict(),
            "model_options": runner.model_options,
            "benchmark_options": {},
            "parameters": {},
            "plan": {},
        }
        current = stage_contexts(runner, provenance)
        enabled = stage_contexts(runner, {**provenance, "model_options": {
            "checkpoint": "/models/cosmos3", "enable_safety_checker": True}})
        self.assertNotEqual(current["predict"], enabled["predict"])
        self.assertEqual(current["cases"], enabled["cases"])

    def test_cosmos_rejects_non_boolean_checker_option(self):
        for value in ("false", "true", 0, 1, None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(TypeError, "boolean"),
            ):
                Cosmos3Nano({"enable_safety_checker": value})

    def test_vbench_selection_keeps_auxiliary_info_and_camera_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {
                    "prompt_en": f"camera {i}",
                    "dimension": ["Camera_Motion"],
                    "auxiliary_info": "zoom_in",
                }
                for i in range(10)
            ]
            others = [d for d in ALL_DIMENSIONS if d != "Camera_Motion"]
            rows += [
                {"prompt_en": d, "dimension": [d], "auxiliary_info": {"d": d}}
                for d in others
            ]
            write_json(root / "vbench2/VBench2_full_info.json", rows)
            # A limit takes the first prompt of each dimension in turn.
            short = tuple(VBench2({"data": str(root), "limit": 8}).cases(None))
            self.assertEqual(
                [c.metadata["record"]["dimension"][0] for c in short],
                list(ALL_DIMENSIONS[:8]),
            )
            self.assertEqual(
                short[0].metadata["record"]["auxiliary_info"],
                {"d": ALL_DIMENSIONS[0]},
            )
            # Full mode must not retain the previous implicit eight-case cap.
            full = tuple(VBench2({"data": str(root)}).cases(None))
            camera = [
                c for c in full if c.metadata["record"]["dimension"] == ["Camera_Motion"]
            ]
            self.assertEqual(len(camera), 10)
            self.assertEqual(camera[0].metadata["record"]["auxiliary_info"], "zoom_in")
            self.assertEqual(len(full), 10 + len(others) - 1 + 20)
            rows.append({"prompt_en": "second mechanics", "dimension": ["Mechanics"]})
            write_json(root / "vbench2/VBench2_full_info.json", rows)
            self.assertEqual(
                len(tuple(VBench2({"data": str(root)}).cases(None))), len(full) + 1
            )

    def test_vbench_rejects_partial_duplicate_and_nan_results(self):
        rows = [
            {"video_path": "/tmp/a.mp4", "video_results": 0.5},
            {"video_path": "/tmp/b.mp4", "video_results": 1.0},
        ]
        paths = [r["video_path"] for r in rows]
        self.assertEqual(vbench_metric([0.75, rows], paths), 0.75)
        for raw in ([0.5, rows[:1]], [0.5, [rows[0], rows[0]]], [math.nan, rows]):
            with self.assertRaises(RuntimeError):
                vbench_metric(raw, paths)

    def test_phyground_subset_omits_unrepresented_domains(self):
        rows = [
            {
                "video": f"v{i}",
                "SA": 4,
                "PTV": 4,
                "persistence": 4,
                "physical": {"laws": {"gravity": {"score": 3}}},
            }
            for i in range(8)
        ]
        metrics = PhyGround()._summarize({"results": rows}, 8)
        self.assertEqual(metrics["overall"], 3.5)
        self.assertEqual(metrics["solid_body"], 3)
        self.assertNotIn("fluid", metrics)
        self.assertNotIn("optical", metrics)
        rows[0]["SA"] = None
        with self.assertRaisesRegex(RuntimeError, "missing scores"):
            PhyGround()._summarize({"results": rows}, 8)

    def test_native_benchmarks_need_data_and_weights_not_source_repo(self):
        options = {
            **{key: f"/{key}" for key in ASSET_OPTIONS if key != "instance_base"},
            "data": "/data",
            "judge": "/judge",
            "judge_base": "/base",
            "judge_lora": "/lora",
            "vision_tower": "/vision",
            "cotracker_checkpoint": "/cotracker2.pth",
        }
        for cls in (
            WorldModelBenchT2V,
            PhyGround,
            VBench2,
        ):
            accepted = {key: value for key, value in options.items() if key in cls.option_schema()}
            requirements = cls(accepted).requirements_for_run()
            self.assertNotIn("third_party", json.dumps(requirements))
            self.assertNotIn("evaluation.py", json.dumps(requirements))

    def test_worldmodelbench_native_eight_questions_and_official_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "frame.mp4").write_bytes(b"fixture")
            seen = []

            def predict(path, prompt):
                seen.append(prompt)
                return "Score: 3." if "Check instruction:" in prompt else "No"

            templates = {
                "instruction": "Check instruction: {instruction}. Let's analyze step-by-step and conclude with 'Score: [score]'.",
                "physical_laws": "Check physics: {physical_laws}. Let's think step-by-step and conclude with 'Yes' or 'No'.",
                "common_sense": "Check common: {common_sense}. Let's think step-by-step and conclude with 'Yes' or 'No'.",
            }
            pool = {
                "instruction": None,
                "physical_laws": ["l1", "l2", "l3", "l4", "l5"],
                "common_sense": ["c1", "c2"],
            }
            raw = score_videos(
                [
                    {
                        "first_frame": "images/frame.jpg",
                        "text_instruction": "A ball falls.",
                    }
                ],
                directory,
                predict,
                templates=templates,
                question_pool=pool,
            )
            self.assertEqual(len(seen), 8)
            self.assertTrue(all("step-by-step" not in s for s in seen))
            metrics = WorldModelBenchT2V()._metrics(raw, 1)
            self.assertEqual(metrics["total"], 10)
            self.assertEqual(metrics["instruction_following"], 3)
            self.assertEqual(metrics["physics_adherence.total"], 5)

    def test_bundled_phyground_uses_official_subquestions_and_parses_each_law(self):
        from worldaakit.benchmarks._backends.phyground._vendor.physics_criteria import CRITERIA
        from worldaakit.benchmarks._backends.phyground._vendor.prompts import PromptConfig
        from worldaakit.benchmarks._backends.phyground._vendor.vlm_common import parse_single_general_score

        cfg = PromptConfig.load("subq+human.yaml")
        prompt = cfg.build_physical_prompt("A ball falls.", "gravity", CRITERIA["gravity"])
        self.assertIn("Sub-questions to consider in your mind", prompt)
        self.assertIn("q1:", prompt)
        key = re.search(r"exactly one key: ([A-Za-z_]+)\.", prompt)[1]
        self.assertEqual(key, "gravity")
        self.assertEqual(parse_single_general_score(json.dumps({key: 3}), key), (3, ""))
        self.assertEqual(parse_single_general_score("<think>why</think>{\"SA\": 4}", "SA"), (4, "why"))
        self.assertEqual(parse_single_general_score("nothing", "SA"), (None, ""))


if __name__ == "__main__":
    unittest.main()
