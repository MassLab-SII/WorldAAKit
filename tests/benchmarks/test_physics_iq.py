from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from worldaakit.benchmarks.physics_iq import PhysicsIQVerified
from worldaakit.benchmarks.physics_iq import PhysicsIQOriginal
from worldaakit.contracts import Artifact, ArtifactBundle, Request
from worldaakit.io import write_json
from worldaakit.models.cosmos3_official import Cosmos3EdgeI2V, Cosmos3NanoI2V
from worldaakit.models.cosmos3_official import Cosmos3SuperI2V
from worldaakit.models.cosmos3_official import generate_batch
from worldaakit.models.minimax_h3 import MiniMaxH3FL2VA
from worldaakit.models.seedance2p5 import Seedance2p5
from worldaakit.models.wan2p2 import _wan_random_seed
from worldaakit._engine.planner import Planner
from worldaakit.registry import Registry
from worldaakit.suite import load_suite


KIT = Path(__file__).resolve().parents[2]


class PhysicsIQIntegrationTest(unittest.TestCase):
    def test_wan_random_seed_is_shared_between_ranks(self):
        dist = Mock()
        dist.is_initialized.return_value = True
        with patch("worldaakit.models.wan2p2.random.randint", return_value=12345):
            self.assertEqual(_wan_random_seed(-1, 0, dist), 12345)
        dist.broadcast_object_list.assert_called_once_with([12345], src=0)
        dist.reset_mock()
        dist.broadcast_object_list.side_effect = lambda values, src: values.__setitem__(0, 12345)
        self.assertEqual(_wan_random_seed(-1, 1, dist), 12345)
        dist.reset_mock()
        self.assertEqual(_wan_random_seed(42, 1, dist), 42)
        dist.broadcast_object_list.assert_not_called()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "frame.jpg"
        self.image.write_bytes(b"fixture image")
        self.request = Request(
            id="request-1", case_id="case-1", endpoint="i2v",
            inputs={
                "prompt": Artifact.value("core.text", "A ball falls."),
                "image": Artifact.file("core.image", self.image),
            },
            outputs=("video",), parameters={"seed": 42, "seconds": 5},
        )

    def test_registry_and_all_physics_iq_examples_remain_compatible(self):
        registry = Registry.discover(strict=True)
        self.assertIs(registry.model("seedance2.5"), Seedance2p5)
        self.assertIs(registry.model("minimax-h3-fl2va"), MiniMaxH3FL2VA)
        self.assertIs(registry.benchmark("physics-iq-original"), PhysicsIQOriginal)
        configs = sorted((KIT / "examples" / "physics-iq-verified").glob("*.yaml"))
        self.assertTrue({
            "physics-iq-verified-smoke.yaml",
            "physics-iq-cosmos3-verified.yaml", "physics-iq-cosmos3-edge-verified.yaml",
            "physics-iq-seedance2.5-verified.yaml", "physics-iq-minimax-h3-verified.yaml",
            "physics-iq-lingbot-v2-verified.yaml", "physics-iq-verified.yaml",
        } <= {config.name for config in configs})
        for config in configs:
            with self.subTest(config=config.name):
                for run in load_suite(config).runs:
                    model = registry.model(run.model.id).spec()
                    benchmark = registry.benchmark(run.benchmark.id).spec()
                    decision = Planner().plan(
                        model, benchmark, endpoint=run.model.endpoint,
                    )
                    self.assertEqual(decision.status, "runnable", decision.reasons)
                    model.endpoint(decision.binding.endpoint).validate_request(
                        replace(self.request, endpoint=decision.binding.endpoint,
                                parameters=run.model.parameters)
                    )

    def benchmark_fixture(self, adapter):
        data = self.root / adapter.benchmark_folder
        frames = data / "switch-frames"
        frames.mkdir(parents=True, exist_ok=True)
        (frames / "0001_switch-frames_anyFPS_demo.jpg").write_bytes(b"image")
        benchmark = adapter({
            "data": str(data),
            "prompt_setting": "op" if adapter is PhysicsIQOriginal else "bpp",
        })
        benchmark._rows = Mock(return_value=[
            {"scenario": f"0001_take-{take}_demo.mp4", "description": "A ball falls.",
             "generated_video_name": "0001_demo.mp4"}
            for take in (1, 2)
        ])
        benchmark.metadata = {**benchmark.metadata, "official_samples": 1}
        return benchmark

    def test_verified_and_original_dispatch_and_score_units(self):
        for adapter in (PhysicsIQVerified, PhysicsIQOriginal):
            with self.subTest(adapter=adapter.id):
                benchmark = self.benchmark_fixture(adapter)
                cases = tuple(benchmark.cases(None))
                self.assertEqual(len(cases), 1)
                self.assertIn("take-1", cases[0].id)
                video = self.root / "video.mp4"
                video.write_bytes(b"video")
                predictions = (ArtifactBundle(
                    case_id=cases[0].id,
                    outputs={"video": Artifact.file("core.video", video)},
                ),)
                run_dir = self.root / adapter.id

                def evaluate(target, payload, **kwargs):
                    self.assertEqual(
                        target,
                        "worldaakit.benchmarks._backends.physics_iq._evaluator.run_physics_iq:evaluate",
                    )
                    self.assertEqual(payload["benchmark_folder"], adapter.benchmark_folder)
                    self.assertEqual(Path(payload["data"]).name, adapter.benchmark_folder)
                    self.assertTrue(Path(payload["descriptions"]).is_file())
                    self.assertNotIn("PYTHONPATH", kwargs["environment"])
                    self.assertEqual(kwargs["runtime"], f"runtime-{adapter.id}")
                    output = Path(payload["results"])
                    write_json(
                        output / adapter.benchmark_folder / "results/physics-iq-run_metrics.json",
                        {"final_score_view": 0.725, "final_score_origround": 43.84,
                         **{key: 0.5 for key in (
                             "score_spatial", "score_spatiotemporal",
                             "score_weighted_spatial", "score_mse", "score_spatial_view",
                             "score_spatiotemporal_view", "score_weighted_spatial_view",
                             "score_mse_view",
                         )}},
                    )

                result = benchmark.evaluate(
                    cases, predictions, SimpleNamespace(run_dir=run_dir, call=evaluate)
                )
                self.assertEqual(result.metrics["physics_iq_original"], 43.84)
                key = "physics_iq_verified_on_original" if adapter is PhysicsIQOriginal else "physics_iq_verified"
                self.assertEqual(result.metrics[key], 72.5)
                self.assertTrue(result.metadata["protocol_complete"])
                self.assertEqual(result.metadata["video_preprocessing"], "first5seconds")

    def test_partial_smoke_skips_official_scoring(self):
        benchmark = self.benchmark_fixture(PhysicsIQVerified)
        benchmark.metadata = {**benchmark.metadata, "official_samples": 198}
        cases = tuple(benchmark.cases(None))
        context = SimpleNamespace(run_dir=self.root, call=Mock())
        predictions = (ArtifactBundle(case_id=cases[0].id, outputs={}),)
        with self.assertRaisesRegex(ValueError, "exactly 198"):
            benchmark.evaluate(cases, predictions, context)
        benchmark.options["allow_partial"] = True
        result = benchmark.evaluate(cases, predictions, context)
        self.assertEqual(result.metrics["official_evaluator_skipped"], 1.0)
        self.assertNotIn("physics_iq_verified", result.metrics)
        context.call.assert_not_called()

    def test_packaged_descriptions_preserve_both_complete_takes(self):
        for adapter, options, filename in (
            (PhysicsIQVerified, {}, "descriptions_base.csv"),
            (PhysicsIQVerified, {"prompt_setting": "op"}, "descriptions_original.csv"),
            (PhysicsIQOriginal, {}, "descriptions_original.csv"),
        ):
            with self.subTest(adapter=adapter.id, options=options):
                benchmark = adapter(options)
                rows = benchmark._rows()
                self.assertEqual(len(rows), 396)
                self.assertEqual(benchmark._descriptions().name, filename)
                for take in (1, 2):
                    self.assertEqual(sum(f"_take-{take}_" in row["scenario"] for row in rows), 198)
                self.assertNotIn("repo", benchmark.option_schema())

    def test_external_evaluator_and_descriptions_options_are_rejected(self):
        for option in ("repo", "descriptions"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "unknown option"):
                PhysicsIQVerified({option: "/unused"})

    def test_original_preserves_explicit_dataset_path_and_reports_original_prompts(self):
        data = self.root / "custom-original-dataset"
        benchmark = PhysicsIQOriginal({"data": str(data)})
        self.assertEqual(benchmark._root(), data)
        self.assertEqual(benchmark.options["prompt_setting"], "op")
        with self.assertRaisesRegex(ValueError, "prompt_setting='op'"):
            PhysicsIQOriginal({"prompt_setting": "bpp"})

    def test_reference_take_cannot_be_generated_as_an_official_run(self):
        for take in ("2", "all"):
            with self.subTest(take=take), self.assertRaisesRegex(ValueError, "ground-truth reference"):
                tuple(PhysicsIQVerified({"take": take}).cases(None))

    def test_named_conda_and_directory_runtimes_check_scorer_and_binaries(self):
        environment = self.root / "environment"
        environment.mkdir()
        for value, kind in (("physics-iq-env", "conda"), (str(environment), "venv")):
            with self.subTest(kind=kind):
                benchmark = PhysicsIQVerified({"environment": value, "data": str(self.root)})
                requirement = benchmark.requirements_for_run()[benchmark.runtime_id]
                self.assertEqual(requirement["kind"], kind)
                checks = "\n".join(requirement["python_checks"])
                self.assertIn("worldaakit.benchmarks._backends.physics_iq._evaluator.run_physics_iq:evaluate", checks)
                self.assertEqual(benchmark.metadata["official_evaluator"],
                                 "physics-IQ run_physics_iq.evaluate@d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48")
                self.assertIn("ffprobe", checks)
                self.assertIn("ffmpeg", checks)

    def test_cosmos_official_models_isolate_the_model_owned_cli(self):
        for adapter in (Cosmos3SuperI2V, Cosmos3EdgeI2V, Cosmos3NanoI2V):
            with self.subTest(adapter=adapter.id):
                context = SimpleNamespace(run_dir=self.root / adapter.id)

                def generate(target, payload, **kwargs):
                    self.assertIs(target, generate_batch)
                    self.assertEqual(kwargs["runtime"], f"runtime-{adapter.id}")
                    self.assertEqual(kwargs["launcher"], "torchrun")
                    self.assertEqual(kwargs["nproc_per_node"], 1)
                    arguments = payload["arguments"]
                    self.assertIn("--parallelism-preset=throughput", arguments)
                    self.assertIn("--keep-going", arguments)
                    inputs = Path(arguments[arguments.index("-i") + 1])
                    output = Path(arguments[arguments.index("-o") + 1])
                    for line in inputs.read_text().splitlines():
                        sample = json.loads(line)
                        directory = output / sample["name"]
                        write_json(directory / "sample_args.json", sample)
                        write_json(directory / "sample_outputs.json", {"status": "success"})
                        (directory / "vision.mp4").write_bytes(b"video")

                context.call = Mock(side_effect=generate)
                model = adapter({
                    "repo": str(self.root), "checkpoint": str(self.root),
                    "environment": str(self.root / "env"), "gpus": "0",
                    "wan_vae": str(self.root / "vae.pth"),
                    "audio_tokenizer": str(self.root / "audio"),
                })
                with (
                    patch("worldaakit.models.cosmos3_official.source_identity", return_value={}),
                    patch("worldaakit.models.cosmos3_official.checkpoint_identity", return_value={}),
                ):
                    model.start(context)
                first = model.invoke_many((self.request,))
                second = model.invoke_many((self.request,))
                self.assertEqual(first, second)
                self.assertEqual(first[0].provenance["model"], adapter.id)
                context.call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
