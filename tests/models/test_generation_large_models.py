from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from model_fixtures import as_request, model_call
from benchmarks.test_generation_benchmarks import FakeContext
from worldaakit.contracts import Artifact, Request
from worldaakit.io import read_json, write_json
from worldaakit._engine.invocation import invoke_model
from worldaakit.models.minimax_h3 import MiniMaxH3
from worldaakit.models.wan2_2 import Wan22I2VA14B
from worldaakit.models.wan2_2 import Wan22T2VA14B
from worldaakit.models import minimax_h3, wan2_2 as wan22


def request(mode="t2v", **parameters):
    inputs = {"prompt": {"data": "Original benchmark prompt.", "uri": None}}
    if mode == "i2v":
        inputs["image"] = {"data": None, "uri": "/first_frame.png"}
    return {"endpoint": mode, "inputs": inputs, "parameters": parameters}


class LargeModelTest(unittest.TestCase):
    def test_wan_preflight_checks_the_bound_route_dependencies(self):
        for endpoint, pipeline in (("t2v", "WanPipeline"), ("i2v", "WanImageToVideoPipeline")):
            with self.subTest(endpoint=endpoint):
                model = wan22.Wan22TI2V5B()
                model.bound_protocol = model.spec().endpoint(endpoint).protocol
                checks = model.runtime_for_run().checks
                self.assertIn("from diffusers import AutoencoderKLWan, " + pipeline, checks)
                self.assertEqual(any("basic_clean" in check for check in checks), endpoint == "i2v")

    def test_wan14b_has_only_its_native_endpoint_and_uses_shared_worker(self):
        for model, endpoint in ((Wan22T2VA14B, "t2v"), (Wan22I2VA14B, "i2v")):
            self.assertEqual(set(model.spec().endpoints), {endpoint})
            instance = model({"checkpoint": "/ckpt"})
            self.assertEqual(instance.execution["predict"].runtime, instance.runtime_id)

    def test_h3_validates_native_generation_controls(self):
        for mode in ("t2v", "i2v"):
            kwargs = minimax_h3.generation_kwargs(as_request(request(mode)))
            self.assertEqual(kwargs["prompt"], "Original benchmark prompt.")
            self.assertEqual(kwargs["num_frames"], 124)
            self.assertEqual(kwargs["num_inference_steps"], 30)
            self.assertNotIn("guidance_scale", kwargs)
        for parameters in (
            {"fps": 16},
            {"frames": 81},
            {"frames": 362},
            {"guidance": 1},
            {"negative_prompt": "bad"},
            {"width": 1344},
            {"width": 1280, "height": 720},
            {"steps": 1},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                minimax_h3.generation_kwargs(as_request(request(**parameters)))
        with self.assertRaisesRegex(ValueError, "incompatible image"):
            minimax_h3.generation_kwargs(as_request({**request("i2v"), "endpoint": "t2v"}))

    def test_h3_offline_assets_and_runtime_require_modular_components(self):
        model = MiniMaxH3({"checkpoint": "/models/H3"})
        requirements = model.requirements_for_run()
        paths = next(value for key, value in requirements.items() if key.startswith("assets-"))["paths"]
        self.assertIn("/models/H3/modular_model_index.json", paths)
        self.assertIn("/models/H3/audio_vae", paths)
        self.assertIn("/models/H3/text_encoder", paths)
        self.assertNotIn("/models/H3/transformer_ref", paths)
        self.assertIn(
            "MiniMaxH3ModularPipeline",
            " ".join(requirements[model.runtime_id]["python_checks"]),
        )

    def test_h3_shards_eight_gpus_into_four_pairs_preserving_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def generate(job):
                responses = []
                for row in job["requests"]:
                    path = Path(row["output_path"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"video")
                    responses.append(
                        {
                            "id": row["id"],
                            "case_id": row["case_id"],
                            "output_path": str(path),
                            "duration_seconds": 1,
                        }
                    )
                write_json(job["responses"], responses)

            requests = tuple(
                Request(
                    id=f"r{i}",
                    case_id=f"c{i}",
                    endpoint="t2v",
                    inputs={"prompt": Artifact.value("core.text", f"p{i}")},
                    outputs=("video",),
                )
                for i in range(9)
            )
            def command(arguments, kwargs):
                self.assertEqual(kwargs["environment"]["HF_HUB_OFFLINE"], "1")
                self.assertNotIn("torch.distributed.run", arguments)
                model_call(arguments, generate)

            context = FakeContext(root, command)
            model = MiniMaxH3({"checkpoint": "/models/H3", "gpus": "0,1,2,3,4,5,6,7"})
            model.start(context)
            outputs = invoke_model(context, model, requests)
            self.assertEqual(
                [row.case_id for row in outputs], [row.case_id for row in requests]
            )
            groups = {
                kwargs["environment"]["CUDA_VISIBLE_DEVICES"]
                for _, kwargs in context.commands
            }
            self.assertEqual(groups, {"0,1", "2,3", "4,5", "6,7"})
            self.assertEqual(
                sorted(
                    len(read_json(args[-1])["payload"]["inputs"]) for args, _ in context.commands
                ),
                [2, 2, 2, 3],
            )
            for devices in (None, "0", "0,1,2"):
                with (
                    self.subTest(devices=devices),
                    self.assertRaisesRegex(ValueError, "complete groups"),
                ):
                    model.options["gpus"] = devices
                    invoke_model(context, model, requests)

    def test_h3_keeps_keyframe_normalization_with_conditioner_on_second_gpu(self):
        records = []

        class Blocks:
            def __init__(self):
                self.sub_blocks = dict.fromkeys(
                    (
                        "before_encode",
                        "text_encoder",
                        "vae_encoder",
                        "denoise",
                        "decode",
                    )
                )

            def init_pipeline(self, checkpoint, components_manager):
                pipe = MagicMock()
                records.append(
                    (tuple(self.sub_blocks), checkpoint, components_manager, pipe)
                )
                return pipe

        factory = MagicMock(return_value=SimpleNamespace(blocks=Blocks()))
        modules = {
            "torch": SimpleNamespace(bfloat16="bf16"),
            "diffusers": SimpleNamespace(
                ModularPipeline=SimpleNamespace(from_pretrained=factory),
                ComponentsManager=MagicMock(side_effect=MagicMock),
            ),
        }
        with patch.dict(sys.modules, modules):
            minimax_h3.load_pipelines("/models/H3", "i2v")
        factory.assert_called_once_with(
            "/models/H3", workflow="fl2va", local_files_only=True
        )
        self.assertEqual(records[0][0], ("before_encode", "text_encoder"))
        self.assertEqual(records[1][0], ("vae_encoder", "denoise", "decode"))
        for (_, checkpoint, manager, pipe), device in zip(
            records, ("cuda:1", "cuda:0")
        ):
            self.assertEqual(checkpoint, "/models/H3")
            pipe.load_components.assert_called_once_with(
                dtype="bf16",
                local_files_only=True,
                pretrained_model_name_or_path=checkpoint,
            )
            manager.enable_auto_cpu_offload.assert_called_once_with(
                device=device, memory_reserve_margin="12GB"
            )

    def test_h3_worker_transfers_conditioning_and_exports_complete_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "input.png"
            Image.new("RGB", (64, 64)).save(image_path)
            item = request("i2v", frames=141, width=1344, height=768)
            item["inputs"]["image"]["uri"] = str(image_path)
            item["output_path"] = str(root / "out.mp4")
            state = MagicMock()
            conditioner = MagicMock(return_value=state)
            generator = MagicMock(return_value={"videos": [list(range(141))]})
            torch = SimpleNamespace(
                cuda=SimpleNamespace(device_count=lambda: 2, set_device=MagicMock()),
                Generator=MagicMock(),
            )
            export = MagicMock(
                side_effect=lambda frames, path, **kwargs: Path(path).write_bytes(
                    b"video"
                )
            )
            modules = {
                "torch": torch,
                "diffusers": SimpleNamespace(),
                "diffusers.utils": SimpleNamespace(export_to_video=export),
            }
            with (
                patch.dict(sys.modules, modules),
                patch.object(
                    minimax_h3, "load_pipelines", return_value=(conditioner, generator)
                ),
            ):
                MiniMaxH3({"checkpoint": "/models/H3"})._load_generator(as_request(item))(as_request(item), Path(item["output_path"]))
            self.assertEqual(
                conditioner.call_args.kwargs["prompt"], "Original benchmark prompt."
            )
            self.assertEqual(conditioner.call_args.kwargs["image"].mode, "RGB")
            self.assertEqual(conditioner.call_args.kwargs["num_frames"], 141)
            state.get.return_value.to.assert_called_once_with("cuda:0")
            self.assertEqual(generator.call_args.kwargs["num_frames"], 141)
            self.assertEqual(generator.call_args.kwargs["width"], 1344)
            self.assertEqual(generator.call_args.kwargs["output"], ["videos"])
            self.assertEqual(export.call_args.kwargs["fps"], 24)
            self.assertTrue(Path(item["output_path"]).is_file())

    def test_wan_forwards_second_expert_guidance_only_when_provided(self):
        for parameters in ({}, {"guidance_2": 3.0}):
            with (
                self.subTest(parameters=parameters),
                tempfile.TemporaryDirectory() as directory,
            ):
                pipeline = MagicMock()
                pipeline.return_value.frames = [["frame"]]
                loader = SimpleNamespace(
                    from_pretrained=MagicMock(return_value=pipeline)
                )
                torch = SimpleNamespace(
                    float32="fp32",
                    bfloat16="bf16",
                    cuda=SimpleNamespace(set_device=MagicMock()),
                    Generator=MagicMock(),
                )

                def export(frames, path, **kwargs):
                    Path(path).write_bytes(b"video")

                modules = {
                    "torch": torch,
                    "diffusers": SimpleNamespace(
                        AutoencoderKLWan=loader,
                        WanPipeline=loader,
                        WanImageToVideoPipeline=loader,
                    ),
                    "diffusers.utils": SimpleNamespace(export_to_video=export),
                }
                item = {
                    **request(**parameters),
                    "output_path": str(Path(directory) / "video.mp4"),
                }
                with (
                    patch.dict(sys.modules, modules),
                ):
                    wan22.Wan22TI2V5B({"checkpoint": "/models/Wan"})._load_generator(as_request(item))(as_request(item), Path(item["output_path"]))
                if parameters:
                    self.assertEqual(pipeline.call_args.kwargs["guidance_scale_2"], 3.0)
                else:
                    self.assertNotIn("guidance_scale_2", pipeline.call_args.kwargs)
