from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from worldaakit import Artifact, BenchmarkAdapter, ModelAdapter, Option
from worldaakit.contracts import Endpoint
from worldaakit.models.minimax_h3 import MiniMaxH3
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import SuiteRunner, load_suite
from worldaakit.models.minimax_h3 import generation_kwargs


class NativeVideo(ModelAdapter):
    id = "native-video"
    endpoints = MiniMaxH3.endpoints
    starts = 0
    requests = []

    def start(self, context):
        super().start(context)
        type(self).starts += 1

    def predict(self, request):
        type(self).requests.append(request)
        generation_kwargs(request)
        video = self.context.run_dir / f"{request.id}.mp4"
        video.write_bytes(b"fixture")
        return {"video": Artifact.file("core.video", video)}


class TextVideoBench(BenchmarkAdapter):
    id = "text-video"
    protocol = "generation.text_to_video"
    inputs = {"prompt": "core.text"}
    outputs = {"video": "core.video"}
    options = {"seed": Option(scope="evaluate")}

    def cases(self, context):
        inputs = {"prompt": "original benchmark prompt"}
        if "image" in self.inputs:
            image = context.run_dir / "image.png"
            image.write_bytes(b"fixture")
            inputs["image"] = image
        yield self.case(
            "scene",
            inputs=inputs,
            parameters={
                "guidance": 6.0,
                "width": 720,
                "height": 480,
                "fps": 8,
                "frames": 49,
                "steps": 50,
                "solver": "unipc",
                "seed": self.options.get("seed", 7),
            },
        )

    def evaluate(self, cases, predictions, context):
        return {"coverage": len(predictions) / len(cases)}


class ImageVideoBench(TextVideoBench):
    id = "image-video"
    protocol = "generation.image_text_to_video"
    inputs = {"prompt": "core.text", "image": "core.image"}


class IncompatibleBench(TextVideoBench):
    id = "incompatible-video"
    protocol = "video.question_answering"


class ParameterResolutionTest(unittest.TestCase):
    def setUp(self):
        NativeVideo.starts, NativeVideo.requests = 0, []
        self.registry = Registry()
        self.registry.register_model(NativeVideo, source="test")
        for bench in (TextVideoBench, ImageVideoBench, IncompatibleBench):
            self.registry.register_benchmark(bench, source="test")

    def runner(self, root, *, parameters=None, seed=7):
        return EvaluationRunner(
            model=NativeVideo.id,
            benchmark=TextVideoBench.id,
            registry=self.registry,
            parameters=parameters,
            benchmark_options={"seed": seed},
            output_dir=root,
        )

    def test_matrix_selects_endpoints_and_adapts_controls_without_manual_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "suite.yaml"
            config.write_text(
                "models: [native-video]\nbenchmarks: [text-video, image-video, incompatible-video]\n"
            )
            result = SuiteRunner(load_suite(config), self.registry).run()
            self.assertTrue(result["success"])
            self.assertEqual(
                [cell["status"] for cell in result["cells"]],
                ["completed", "completed", "not_applicable"],
            )
            self.assertEqual([r.endpoint for r in NativeVideo.requests], ["t2v", "i2v"])
            for request in NativeVideo.requests:
                self.assertEqual(
                    request.inputs["prompt"].data, "original benchmark prompt"
                )
                self.assertEqual(request.parameters["seed"], 7)
                self.assertEqual(request.parameters["fps"], 24)
                self.assertEqual(request.parameters["frames"], 124)
                self.assertEqual(request.parameters["steps"], 30)
                self.assertIsNone(request.parameters["guidance"])
                self.assertIsNone(request.parameters["width"])
                self.assertNotIn("solver", request.parameters)

    def test_explicit_valid_override_wins_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            overrides = {"frames": 141, "steps": 20, "width": 1280, "height": 704}
            runner = self.runner(Path(directory), parameters=overrides)
            result = runner.run()
            self.assertTrue(result["success"])
            for key, value in overrides.items():
                self.assertEqual(NativeVideo.requests[0].parameters[key], value)
            prediction = result["stages"]["predict"]["outputs"]["predictions"]["data"][
                0
            ]
            self.assertEqual(
                prediction["provenance"]["parameters"],
                dict(NativeVideo.requests[0].parameters),
            )

    def test_changing_native_defaults_reuses_existing_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertTrue(self.runner(root).run()["success"])
            endpoints = deepcopy(NativeVideo.endpoints)
            endpoints["t2v"]["parameters"]["properties"]["steps"]["default"] = 20
            with patch.object(NativeVideo, "endpoints", endpoints):
                result = self.runner(root).run()
                self.assertTrue(result["success"])
                self.assertEqual(result["stages"]["cases"]["status"], "cached")
                self.assertEqual(result["stages"]["predict"]["status"], "cached")
                repeated = self.runner(root).run()
                self.assertEqual(repeated["stages"]["predict"]["status"], "cached")
                self.assertEqual(len(NativeVideo.requests), 1)

    def test_invalid_explicit_parameters_are_blocked_before_model_start(self):
        for overrides in (
            {"guidance": 6},
            {"fps": 8},
            {"frames": 81},
            {"width": 720, "height": 480},
            {"typo": 1},
            {"steps": 1},
        ):
            with (
                self.subTest(overrides=overrides),
                tempfile.TemporaryDirectory() as directory,
            ):
                runner = self.runner(Path(directory), parameters=overrides)
                decision = runner.plan(inspect_readiness=False)
                self.assertEqual(decision.status, "blocked")
                self.assertIn("invalid parameter", decision.reasons[0])
                self.assertEqual(NativeVideo.starts, 0)

    def test_cross_field_errors_are_checked_on_complete_requests_before_start(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.runner(Path(directory), parameters={"width": 1280}).run()
            self.assertFalse(result["success"])
            self.assertIn("height", result["stages"]["predict"]["error"])
            self.assertEqual(NativeVideo.starts, 0)

    def test_case_parameter_error_is_reported_before_model_start(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.runner(Path(directory), seed="invalid").run()
            self.assertFalse(result["success"])
            self.assertIn("case scene", result["stages"]["predict"]["error"])
            self.assertIn("seed", result["stages"]["predict"]["error"])
            self.assertEqual(NativeVideo.starts, 0)

    def test_undeclared_parameter_policy_preserves_legacy_merge(self):
        endpoint = Endpoint("test", {}, {"answer": "core.text"})
        self.assertEqual(
            endpoint.resolve_parameters({"guidance": 6, "custom": 7}, {"guidance": 5}),
            {"guidance": 5, "custom": 7},
        )

    def test_planning_leaves_required_case_controls_for_execution(self):
        endpoint = Endpoint(
            "test",
            {},
            {"answer": "core.text"},
            parameters={
                "type": "object",
                "required": ["seed"],
                "properties": {"seed": {"type": "integer"}},
            },
        )
        endpoint.resolve_parameters(partial=True)
        self.assertEqual(endpoint.resolve_parameters({"seed": 8}), {"seed": 8})
        with self.assertRaisesRegex(ValueError, "required property"):
            endpoint.resolve_parameters()

    def test_planning_does_not_reject_case_supplied_composite_parameters(self):
        endpoint = Endpoint(
            "test",
            {},
            {"answer": "core.text"},
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "seed": {"type": "integer"},
                    "salt": {"type": "integer"},
                },
                "oneOf": [{"required": ["seed"]}, {"required": ["salt"]}],
            },
        )
        self.assertEqual(endpoint.resolve_parameters(partial=True), {})
        self.assertEqual(endpoint.resolve_parameters({"seed": 8}), {"seed": 8})
        with self.assertRaisesRegex(ValueError, "seed"):
            endpoint.resolve_parameters(overrides={"seed": "invalid"}, partial=True)


if __name__ == "__main__":
    unittest.main()
