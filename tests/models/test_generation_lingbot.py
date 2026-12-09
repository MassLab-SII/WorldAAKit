from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from model_fixtures import as_request, model_call
from benchmarks.test_generation_benchmarks import FakeContext
from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.vbench2 import VBench2
from worldaakit.benchmarks.worldmodelbench import (
    WorldModelBenchI2V,
    WorldModelBenchT2V,
)
from worldaakit.contracts import Artifact, Request
from worldaakit.io import read_json, write_json
from worldaakit._engine.invocation import invoke_model
from worldaakit.models.lingbot_world_v2 import (
    LingBotWorldV2CausalPretrain,
    BACKEND_VERSION,
    SOURCE_REVISION,
)
from worldaakit._engine.planner import bind
from worldaakit.registry import Registry
from worldaakit.suite import load_suite
from worldaakit.models import lingbot_world_v2 as worker


def request(**parameters):
    return {
        "id": "r0",
        "case_id": "c0",
        "endpoint": "i2v",
        "inputs": {
            "prompt": {"data": "A ball falls.", "uri": None},
            "image": {"data": None, "uri": "/frame.png"},
        },
        "parameters": parameters,
    }


class LingBotTest(unittest.TestCase):
    def test_native_i2v_is_discovered_and_t2v_is_incompatible(self):
        self.assertIs(
            Registry.discover(strict=True).model(LingBotWorldV2CausalPretrain.id),
            LingBotWorldV2CausalPretrain,
        )
        for benchmark in (WorldModelBenchI2V, PhyGround):
            self.assertEqual(
                bind(LingBotWorldV2CausalPretrain.spec(), benchmark.spec()).endpoint, "i2v"
            )
        for benchmark in (WorldModelBenchT2V, VBench2):
            with self.assertRaises(ValueError):
                bind(LingBotWorldV2CausalPretrain.spec(), benchmark.spec())
        with self.assertRaises(KeyError):
            Registry.discover(strict=True).model("lingbot-world-v2-14b-causal-fast")

    def test_native_defaults_override_foreign_sampler_defaults(self):
        endpoint = LingBotWorldV2CausalPretrain.spec().endpoint("i2v")
        parameters = endpoint.resolve_parameters(
            {
                "seed": 17,
                "frames": 81,
                "fps": 8,
                "steps": 50,
                "guidance": 6,
                "height": 480,
                "width": 720,
                "solver": "unipc",
                "negative_prompt": "bad",
            }
        )
        self.assertEqual(parameters["seed"], 17)
        self.assertEqual(parameters["frames"], 77)
        self.assertEqual(parameters["guidance"], 5.0)
        self.assertEqual(parameters["steps"], 40)
        self.assertIsNone(parameters["negative_prompt"])
        self.assertNotIn("width", parameters)
        self.assertNotIn("solver", parameters)
        kwargs = worker.generation_kwargs(as_request(request(**parameters)))
        self.assertIsNone(kwargs["action_path"])
        self.assertNotIn("timesteps_index", kwargs)
        for override in (
            {"guidance": 6},
            {"guidance": None},
            {"fps": 24},
            {"steps": 50},
            {"camera_mode": "moving"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                endpoint.resolve_parameters(overrides=override)

    def test_frame_validation_prevents_official_silent_truncation(self):
        for frames in (13, 29, 77, 93, 349):
            kwargs = worker.generation_kwargs(as_request(request(frames=frames)))
            latent_frames = (
                ((frames - 1) // 4 + 1) // kwargs["chunk_size"] * kwargs["chunk_size"]
            )
            self.assertEqual((latent_frames - 1) * 4 + 1, frames)
        for frames in (0, 9, 49, 81, 361, 77.1, True):
            with (
                self.subTest(frames=frames),
                self.assertRaisesRegex(ValueError, "16.n-3"),
            ):
                worker.generation_kwargs(as_request(request(frames=frames)))

    def test_invalid_controls_fail_before_model_loading(self):
        for parameters in (
            {"guidance": 0},
            {"steps": 4},
            {"fps": 24},
            {"negative_prompt": "bad"},
            {"max_area": 0},
            {"shift": float("nan")},
            {"seed": -1},
            {"camera_mode": "moving"},
            {"camera_mode": "fixed"},
            {"action_path": "/camera"},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                worker.generation_kwargs(as_request(request(**parameters)))
        with self.assertRaisesRegex(ValueError, "first-frame"):
            worker.generation_kwargs(as_request({**request(), "endpoint": "t2v"}))

    def test_requirements_use_external_repo_and_keep_a_separate_environment(self):
        with self.assertRaisesRegex(ValueError, "requires repo"):
            LingBotWorldV2CausalPretrain(
                {"checkpoint": "/models/lingbot", "cache_dir": "/cache"}
            ).requirements_for_run()
        model = LingBotWorldV2CausalPretrain(
            {"checkpoint": "/models/lingbot", "repo": "/repos/lingbot", "cache_dir": "/cache"}
        )
        requirements = model.requirements_for_run()
        self.assertFalse(
            any(r["kind"] in {"git", "patch"} for r in requirements.values())
        )
        self.assertEqual(model.options["repo"], str(Path("/repos/lingbot").resolve()))
        self.assertEqual(
            requirements[model.runtime_id]["env_name"], "worldaakit-lingbot"
        )
        self.assertNotIn("depends_on", requirements[model.runtime_id])
        self.assertTrue(
            Path(requirements[model.runtime_id]["environment_file"]).is_file()
        )
        self.assertIn(
            "check_runtime", requirements[model.runtime_id]["python_checks"][0]
        )
        for size in (0, 3, True, 2.5, "invalid"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                LingBotWorldV2CausalPretrain({"gpus_per_worker": size})

    def test_shared_assets_follow_native_checkpoint_first_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint, assets = root / "pretrain", root / "shared"
            checkpoint.mkdir()
            local_vae = checkpoint / "Wan2.1_VAE.pth"
            local_vae.write_bytes(b"vae")
            expected = (
                assets / "models_t5_umt5-xxl-enc-bf16.pth",
                local_vae,
                assets / "google/umt5-xxl",
            )
            model = LingBotWorldV2CausalPretrain(
                {"checkpoint": str(checkpoint), "assets_dir": str(assets), "repo": str(root / "repo")}
            )
            self.assertEqual([Path(p) for p in model.runtime_for_run().assets[2:]], list(expected))
            self.assertEqual(worker.shared_asset_paths(checkpoint, assets), expected)

    def test_checkpoint_check_finds_missing_shards_without_requiring_absent_config(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "models_t5_umt5-xxl-enc-bf16.pth",
                "Wan2.1_VAE.pth",
                "part1.safetensors",
            ):
                (root / name).write_bytes(b"weights")
            write_json(
                root / "model.safetensors.index.json",
                {
                    "weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"},
                },
            )
            with self.assertRaisesRegex(FileNotFoundError, "part2"):
                worker.check_checkpoint(root)
            (root / "part2.safetensors").write_bytes(b"weights")
            worker.check_checkpoint(root)

    def test_cpu_preflight_skips_wan_import_so_cuda_is_never_initialized(self):
        cuda = SimpleNamespace(
            is_available=lambda: False,
            current_device=MagicMock(side_effect=AssertionError("no CUDA driver")),
        )
        tokenizer = MagicMock()
        attention = MagicMock()
        modules = {
            "torch": SimpleNamespace(cuda=cuda),
            "imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: "/ffmpeg"),
            "flash_attn": SimpleNamespace(flash_attn_func=attention),
            "transformers": SimpleNamespace(AutoTokenizer=tokenizer),
        }
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "wan").mkdir()
            (repo / "wan" / "image2video.py").write_text("# stub\n", encoding="utf-8")
            with (
                patch.dict(sys.modules, modules),
                patch.object(worker, "load_backend", side_effect=AssertionError("must not import wan on CPU")),
                patch.object(worker, "source_identity", return_value={"commit": SOURCE_REVISION}) as src_id,
                patch.object(worker, "check_checkpoint") as checkpoint,
                patch.object(worker.subprocess, "run") as ffmpeg,
            ):
                worker.check_runtime("/checkpoint", repo=str(repo))
        cuda.current_device.assert_not_called()
        attention.assert_not_called()
        src_id.assert_called_once_with(str(repo.resolve()), SOURCE_REVISION)
        checkpoint.assert_called_once_with("/checkpoint", None)
        tokenizer.from_pretrained.assert_called_once_with(
            "/checkpoint/google/umt5-xxl", local_files_only=True
        )
        self.assertEqual(ffmpeg.call_args.args[0], ["/ffmpeg", "-version"])

    def test_gpu_groups_preserve_requests_and_generation_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def generate(job):
                rows = []
                for item in job["requests"]:
                    output = Path(item["output_path"])
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"video")
                    write_json(
                        output.with_suffix(".json"),
                        {
                            "generation": {"action_path": None},
                            "infer_mode": "causal_pretrain",
                            "source_revision": SOURCE_REVISION,
                        },
                    )
                    rows.append(
                        {
                            "id": item["id"],
                            "case_id": item["case_id"],
                            "output_path": str(output),
                            "duration_seconds": 1,
                        }
                    )
                write_json(job["responses"], rows)

            def command(argv, kwargs):
                self.assertEqual(argv.count("torch.distributed.run"), 1)
                self.assertIn("--nproc_per_node=4", argv)
                model_call(argv, generate)

            context = FakeContext(root, command)
            model = LingBotWorldV2CausalPretrain(
                {
                    "checkpoint": "/models/lingbot",
                    "repo": "/repos/lingbot",
                    "gpus": "0,1,2,3,4,5,6,7",
                    "gpus_per_worker": "4",
                }
            )
            model.start(context)
            requests = tuple(
                Request(
                    id=f"r{i}",
                    case_id=f"c{i}",
                    endpoint="i2v",
                    outputs=("video",),
                    inputs={
                        "prompt": Artifact.value("core.text", "A ball falls."),
                        "image": Artifact.file("core.image", "/frame.png"),
                    },
                )
                for i in range(3)
            )
            bundles = invoke_model(context, model, requests)
            self.assertEqual(
                [b.case_id for b in bundles], [r.case_id for r in requests]
            )
            self.assertEqual(
                {k["environment"]["CUDA_VISIBLE_DEVICES"] for _, k in context.commands},
                {"0,1,2,3", "4,5,6,7"},
            )
            self.assertIsNone(bundles[0].provenance["generation"]["action_path"])
            self.assertEqual(bundles[0].provenance["infer_mode"], "causal_pretrain")
            self.assertEqual(bundles[0].provenance["source_revision"], SOURCE_REVISION)
            model.options["gpus"] = "0,1,2"
            with self.assertRaisesRegex(ValueError, "complete groups"):
                invoke_model(context, model, requests)

    def test_distributed_launch_is_declared_for_framework(self):
        model = LingBotWorldV2CausalPretrain({"checkpoint": "/ckpt", "repo": "/repo", "gpus": 8, "gpus_per_worker": 8})
        spec = model.execution["predict"]
        self.assertEqual(spec.launcher, "torchrun")
        self.assertEqual(spec.gpus_per_replica, 8)
        self.assertTrue(spec.shard)
        self.assertEqual(LingBotWorldV2CausalPretrain({"checkpoint": "/ckpt", "repo": "/repo"}).execution["predict"].launcher, "python")

    def run_fake_pipeline(self, root, *, output_frames=77, rank=0, size=1):
        image = root / "image.png"
        Image.new("RGB", (80, 48)).save(image)
        items = []
        for i in range(2):
            item = request()
            item.update(
                id=f"r{i}", case_id=f"c{i}", output_path=str(root / f"outputs/{i}.mp4")
            )
            item["inputs"]["image"]["uri"] = str(image)
            items.append(item)
        pipeline = MagicMock()
        pipeline.generate.return_value = (
            np.zeros((3, output_frames, 48, 80)) if rank == 0 else None
        )
        factory = MagicMock(return_value=pipeline)
        export = MagicMock(
            side_effect=lambda **kw: Path(kw["save_file"]).write_bytes(b"mp4")
        )
        dist = MagicMock()
        dist.broadcast_object_list.side_effect = lambda flags, **kw: flags.__setitem__(
            0, False
        )
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, set_device=MagicMock()),
            distributed=dist,
        )
        modules = {
            "torch": torch,
            "torch.distributed": dist,
        }
        backend = SimpleNamespace(
            WanI2VCausal=factory,
            WAN_CONFIGS={"i2v-A14B": object()},
            init_distributed_group=MagicMock(),
            save_video=export,
        )
        def execute():
            model = LingBotWorldV2CausalPretrain({"checkpoint": "/models/lingbot", "repo": "/repos/lingbot", "gpus_per_worker": size,
                                           "assets_dir": "/shared"})
            generate = model._load_generator(as_request(items[0]))
            for row in items:
                generate(as_request(row), Path(row["output_path"]))

        with (
            patch.dict(sys.modules, modules),
            patch.object(worker, "load_backend", return_value=backend),
            patch.object(worker, "source_identity", return_value={"commit": SOURCE_REVISION}),
            patch.dict(
                os.environ,
                {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(size)},
            ),
        ):
            if output_frames != 77:
                with self.assertRaisesRegex(RuntimeError, "video shape"):
                    execute()
            else:
                execute()
                if rank == 0 and size == 1:
                    execute()  # complete per-video artifacts are reusable
        return factory, pipeline, export

    def test_worker_reuses_pretrain_pipeline_without_camera_conditioning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory, pipeline, export = self.run_fake_pipeline(root)
            self.assertEqual(
                factory.call_count, 2
            )  # one instance per job, not per request
            self.assertEqual(
                pipeline.generate.call_count, 2
            )  # cached second job generates nothing
            self.assertEqual(factory.call_args.kwargs["infer_mode"], "causal_pretrain")
            self.assertEqual(factory.call_args.kwargs["assets_dir"], "/shared")
            kwargs = pipeline.generate.call_args.kwargs
            self.assertEqual(kwargs["input_prompt"], "A ball falls.")
            self.assertEqual(kwargs["frame_num"], 77)
            self.assertEqual(kwargs["chunk_size"], 4)
            self.assertNotIn("guide_scale", kwargs)
            self.assertIsNone(kwargs["action_path"])
            self.assertEqual(export.call_args.kwargs["fps"], 16)
            record = read_json(root / "outputs/0.json")
            self.assertEqual(record["generation"]["width"], 80)
            self.assertIsNone(record["generation"]["action_path"])
            self.assertEqual(record["generation"]["guidance"], 5.0)
            self.assertEqual(record["generation"]["steps"], 40)
            self.assertEqual(record["generation"]["negative_prompt"], "upstream_default")
            self.assertEqual(record["backend_version"], BACKEND_VERSION)
            self.assertFalse((root / "camera").exists())

    def test_wrong_frame_count_is_not_saved_as_a_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, export = self.run_fake_pipeline(root, output_frames=73)
            export.assert_not_called()
            self.assertFalse(list(root.glob("outputs/*.mp4")))

    def test_only_rank_zero_exports_and_writes_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            factory, pipeline, export = self.run_fake_pipeline(root, rank=1, size=2)
            self.assertTrue(factory.call_args.kwargs["dit_fsdp"])
            self.assertEqual(pipeline.generate.call_count, 2)
            export.assert_not_called()
            self.assertFalse((root / "responses.json").exists())

    def test_suite_selects_i2v_and_applies_test_limit(self):
        options = {"checkpoint": "/models/lingbot", "repo": "/repos/lingbot", "assets_dir": "/models/shared"}
        parameters = LingBotWorldV2CausalPretrain.spec().endpoint("i2v").resolve_parameters()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "suite.json"
            write_json(
                config,
                {
                    "runs": [
                        {
                            "model": LingBotWorldV2CausalPretrain.id,
                            "model_options": options,
                            "parameters": parameters,
                            "benchmark": benchmark,
                        }
                        for benchmark in ("worldmodelbench-i2v", "phyground")
                    ]
                },
            )
            full, small = load_suite(config), load_suite(config, test_mode=True)
        registry = Registry.discover(strict=True)
        for full_run, test_run in zip(full.runs, small.runs):
            self.assertNotIn("limit", full_run.benchmark.options)
            self.assertEqual(test_run.benchmark.options["limit"], 8)
            self.assertIsNone(full_run.model.endpoint)
            self.assertEqual(full_run.model, test_run.model)
            self.assertEqual(
                bind(
                    LingBotWorldV2CausalPretrain.spec(),
                    registry.benchmark(full_run.benchmark.id).spec(),
                ).endpoint,
                "i2v",
            )
            model = LingBotWorldV2CausalPretrain(full_run.model.options)
            self.assertEqual(model.options["gpus_per_worker"], 1)
            self.assertEqual(model.options["assets_dir"], options["assets_dir"])
            worker.generation_kwargs(as_request(request(**full_run.model.parameters)))


if __name__ == "__main__":
    unittest.main()
