from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from model_fixtures import as_request
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from worldaakit.models.cosmos3 import Cosmos3Edge
from worldaakit.models.cosmos3 import Cosmos3Super
from worldaakit.models.cosmos3 import Cosmos3SuperImage2Video
from worldaakit._engine.planner import bind
from worldaakit.registry import Registry
from worldaakit.models import cosmos3


class CosmosVariantTest(unittest.TestCase):
    def test_each_route_invokes_the_shared_pipeline_and_writes_the_declared_artifact(self):
        from PIL import Image

        frame = Image.new("RGB", (16, 16), "red")
        pipe = MagicMock(side_effect=lambda **kwargs: SimpleNamespace(video=[frame] * kwargs["num_frames"]))
        pipeline = MagicMock()
        pipeline.from_pretrained.return_value = pipe

        def export(frames, path, fps, macro_block_size):
            self.assertEqual((len(frames), fps, macro_block_size), (3, 16, 1))
            Path(path).write_bytes(b"video fixture")

        modules = {
            "torch": MagicMock(),
            "diffusers": SimpleNamespace(Cosmos3OmniPipeline=pipeline, UniPCMultistepScheduler=MagicMock()),
            "diffusers.utils": SimpleNamespace(export_to_video=export),
        }
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            root = Path(directory)
            image = root / "first.png"
            frame.convert("L").save(image)
            for endpoint, output, suffix in (("t2i", "image", ".png"), ("t2v", "video", ".mp4"),
                                             ("i2v", "video", ".mp4")):
                inputs = {"prompt": {"data": "fixture"}}
                if endpoint == "i2v":
                    inputs["image"] = {"uri": str(image)}
                request = as_request({"endpoint": endpoint, "inputs": inputs, "parameters": {"frames": 3}})
                model = Cosmos3Edge({"checkpoint": directory})
                model.start(SimpleNamespace(run_dir=root))
                artifact = model.invoke(request).outputs[output]
                self.assertEqual((artifact.type_id, Path(artifact.uri).suffix), ("core." + output, suffix))
                self.assertEqual(pipe.call_args.kwargs["num_frames"], 1 if output == "image" else 3)
                self.assertEqual("image" in pipe.call_args.kwargs, endpoint == "i2v")
                if endpoint == "i2v":
                    self.assertEqual(pipe.call_args.kwargs["image"].mode, "RGB")
                model.close()

    def test_variants_bind_generation_protocols_without_rewriting_prompts(self):
        from worldaakit import BenchmarkAdapter
        from worldaakit.protocols import TEXT_TO_IMAGE

        class TextToImageBenchmark(BenchmarkAdapter):
            id = "fixture-t2i"
            protocol = TEXT_TO_IMAGE

        registry = Registry.discover(strict=True)
        for adapter in (Cosmos3Edge, Cosmos3Super):
            for benchmark_id, benchmark_spec, endpoint_id in (
                ("fixture-t2i", TextToImageBenchmark.spec(), "t2i"),
                ("worldmodelbench-t2v", registry.benchmark("worldmodelbench-t2v").spec(), "t2v"),
                ("worldmodelbench-i2v", registry.benchmark("worldmodelbench-i2v").spec(), "i2v"),
                ("phyground", registry.benchmark("phyground").spec(), "i2v"),
            ):
                with self.subTest(model=adapter.id, benchmark=benchmark_id):
                    binding = bind(adapter.spec(), benchmark_spec)
                    self.assertEqual(binding.endpoint, endpoint_id)
                    parameters = adapter.spec().endpoint(endpoint_id).resolve_parameters(
                        overrides={
                            "frames": 1 if endpoint_id == "t2i" else 121,
                            "add_resolution_template": False,
                            "add_duration_template": False,
                        }
                    )
                    inputs = {"prompt": {"data": "original benchmark prompt"}}
                    if endpoint_id == "i2v":
                        inputs["image"] = {"uri": "/fixtures/first-frame.jpg"}
                    kwargs = cosmos3.generation_kwargs(
                        as_request({
                            "endpoint": endpoint_id,
                            "parameters": parameters,
                            "inputs": inputs,
                        })
                    )
                    self.assertEqual(kwargs["prompt"], "original benchmark prompt")
                    self.assertEqual(
                        kwargs["num_frames"],
                        parameters["frames"],
                    )
                    self.assertIs(kwargs["add_resolution_template"], False)
                    self.assertIs(kwargs["add_duration_template"], False)

    def test_variants_use_local_shared_worker_and_only_declared_modalities(self):
        self.assertEqual(set(Cosmos3Edge.spec().endpoints), {"chat", "t2i", "t2v", "i2v"})
        self.assertEqual(set(Cosmos3Super.spec().endpoints), {"chat", "t2i", "t2v", "i2v"})
        for adapter in (Cosmos3Edge, Cosmos3Super, Cosmos3SuperImage2Video):
            model = adapter({"checkpoint": "/models/" + adapter.id})
            self.assertEqual(model.execution["predict"].runtime, model.runtime_id)
            self.assertIs(model.options["enable_safety_checker"], False)
            requirements = model.requirements_for_run()
            self.assertFalse(
                any("llava" in str(value).lower() for value in requirements.values())
            )

    def test_super_image2video_binds_i2v_without_advertising_t2v(self):
        registry = Registry.discover(strict=True)
        model = registry.model("cosmos3-super-image2video").spec()
        self.assertEqual(set(model.endpoints), {"i2v"})
        self.assertEqual(registry.model("cosmos3-super-image2video").default_checkpoint_repo, "nvidia/Cosmos3-Super-Image2Video")
        for benchmark in ("worldmodelbench-i2v", "phyground"):
            with self.subTest(benchmark=benchmark):
                binding = bind(model, registry.benchmark(benchmark).spec())
                self.assertEqual(binding.endpoint, "i2v")
                self.assertEqual(binding.inputs, {"prompt": "prompt", "image": "image"})
        for benchmark in ("worldmodelbench-t2v", "vbench2"):
            with self.subTest(benchmark=benchmark), self.assertRaises(ValueError):
                bind(model, registry.benchmark(benchmark).spec())

    def test_worker_applies_variant_scheduler_and_offload_without_remote_loading(self):
        for model, flow_shift, offload in (
            (Cosmos3Edge(), 12.0, "model"),
            (Cosmos3Super(), 10.0, "none"),
            (Cosmos3Super({"cpu_offload": True}), 10.0, "model"),
            (Cosmos3Super({"sequential_cpu_offload": True}), 10.0, "sequential"),
            (Cosmos3SuperImage2Video(), 5.0, "none"),
        ):
            pipeline, scheduler = MagicMock(), MagicMock()
            modules = {
                "torch": SimpleNamespace(cuda=MagicMock(), bfloat16="bf16"),
                "PIL": SimpleNamespace(Image=MagicMock()),
                "diffusers": SimpleNamespace(
                    Cosmos3OmniPipeline=pipeline,
                    UniPCMultistepScheduler=scheduler,
                ),
                "diffusers.utils": SimpleNamespace(export_to_video=MagicMock()),
                "cosmos_guardrail": None,
            }
            with (
                self.subTest(model=model.id, offload=offload),
                patch.dict(sys.modules, modules),
            ):
                model.options["checkpoint"] = "/local/model"
                model._load_generator(as_request({"endpoint": "t2v", "inputs": {"prompt": {"data": "prompt"}}}))
            self.assertIs(
                pipeline.from_pretrained.call_args.kwargs["local_files_only"], True
            )
            self.assertIs(
                pipeline.from_pretrained.call_args.kwargs["enable_safety_checker"],
                False,
            )
            self.assertEqual(
                scheduler.from_config.call_args.kwargs["flow_shift"], flow_shift
            )
            pipe = pipeline.from_pretrained.return_value
            if offload == "sequential":
                pipe.enable_sequential_cpu_offload.assert_called_once_with(gpu_id=0)
                pipe.enable_model_cpu_offload.assert_not_called()
                pipe.to.assert_not_called()
            elif offload == "model":
                pipe.enable_model_cpu_offload.assert_called_once_with(gpu_id=0)
                pipe.enable_sequential_cpu_offload.assert_not_called()
                pipe.to.assert_not_called()
            else:
                pipe.to.assert_called_once_with("cuda:0")
                pipe.enable_model_cpu_offload.assert_not_called()
                pipe.enable_sequential_cpu_offload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
