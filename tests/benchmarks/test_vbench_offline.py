from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from worldaakit.benchmarks._backends.vbench2._vendor._models import (
    load_cotracker2,
    load_llava_video,
    local_model,
)
from worldaakit.benchmarks._backends.vbench2._vendor._assets import (
    ASSET_OPTIONS,
    DIMENSION_ASSETS,
    LLAVA,
)
from worldaakit.benchmarks.vbench2 import VBench2, score_job

# Dimensions scored by the LLaVA-Video judge alone.
LLAVA_DIMENSIONS = tuple(d for d, keys in DIMENSION_ASSETS.items() if keys == LLAVA)


def model(root):
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"weights")
    return str(root.resolve())


class VBenchOfflineTest(unittest.TestCase):
    def test_instance_preflight_catches_qwen_vision_dependency_before_loading_model(
        self,
    ):
        from worldaakit.benchmarks._backends.vbench2._vendor import _assets

        with (
            patch.object(
                _assets,
                "instance_assets",
                return_value=(Path("/adapter"), Path("/base")),
            ),
            patch.dict(sys.modules, {"qwen_vl_utils": None}),
            self.assertRaisesRegex(ModuleNotFoundError, "qwen_vl_utils"),
        ):
            _assets.check_assets(("Instance_Preservation",), {})

    def test_ffmpeg_preflight_rejects_unusable_binary_and_encoder(self):
        from worldaakit.benchmarks._backends.vbench2._vendor._assets import check_ffmpeg

        with (
            patch("shutil.which", return_value="/env/bin/ffmpeg"),
            patch(
                "subprocess.run",
                return_value=SimpleNamespace(
                    returncode=127,
                    stderr="libiconv.so.2: cannot open shared object file",
                ),
            ) as run,
            self.assertRaisesRegex(RuntimeError, "libiconv.so.2"),
        ):
            check_ffmpeg()
        self.assertIn("libx264", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 15)
        with (
            patch("shutil.which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "ffmpeg is required"),
        ):
            check_ffmpeg()

    def test_instance_preflight_loads_local_processor_without_model_weights(self):
        from worldaakit.benchmarks._backends.vbench2._vendor import _assets

        processor = MagicMock()
        swift = SimpleNamespace(
            InferRequest=object,
            RequestConfig=object,
            get_model_tokenizer=MagicMock(),
            get_template=MagicMock(),
            PtEngine=SimpleNamespace(from_model_template=MagicMock()),
        )
        modules = {
            "qwen_vl_utils": SimpleNamespace(vision_process=object),
            "swift.llm": swift,
            "swift.tuners": SimpleNamespace(
                Swift=SimpleNamespace(from_pretrained=MagicMock())
            ),
            "transformers": SimpleNamespace(
                AutoProcessor=processor, Qwen2_5_VLForConditionalGeneration=MagicMock()
            ),
            "av": SimpleNamespace(),
            "worldaakit.benchmarks._backends.vbench2._vendor.instance_preservation": SimpleNamespace(),
        }
        with (
            patch.object(
                _assets,
                "instance_assets",
                return_value=(Path("/adapter"), Path("/base")),
            ),
            patch.object(_assets, "check_ffmpeg") as check_encoder,
            patch.dict(sys.modules, modules),
        ):
            _assets.check_assets(("Instance_Preservation",), {})
        processor.from_pretrained.assert_called_once_with(
            "/base", local_files_only=True
        )
        swift.get_model_tokenizer.assert_not_called()
        modules["transformers"].Qwen2_5_VLForConditionalGeneration.assert_not_called()
        check_encoder.assert_called_once()

    def test_local_model_rejects_missing_shard_and_remote_repository_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(model(Path(directory) / "model"))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "missing.safetensors"}})
            )
            with self.assertRaisesRegex(FileNotFoundError, "missing.safetensors"):
                local_model(root, "judge")
            with self.assertRaises(FileNotFoundError):
                local_model("lmms-lab/does-not-exist", "judge")

    def test_llava_uses_local_siglip_class_and_propagates_original_load_error(self):
        with tempfile.TemporaryDirectory() as directory:
            assets = {
                "llava": model(Path(directory) / "judge"),
                "vision_tower": model(Path(directory) / "siglip"),
            }
            original = MagicMock(
                side_effect=AssertionError("local SigLIP routed to CLIP")
            )
            arch = SimpleNamespace(build_vision_tower=original)
            siglip = MagicMock(return_value="vision")

            def load(*args, **kwargs):
                cfg = SimpleNamespace(
                    mm_vision_tower=kwargs["overwrite_config"]["mm_vision_tower"]
                )
                self.assertEqual(
                    arch.build_vision_tower(cfg, delay_load=True), "vision"
                )
                self.assertTrue(kwargs["local_files_only"])
                self.assertEqual(kwargs["device_map"], "cuda:0")
                self.assertEqual(args[0], assets["llava"])
                raise RuntimeError("original local load error")

            loader = MagicMock(side_effect=load)
            modules = {
                "llava": SimpleNamespace(),
                "llava.model": SimpleNamespace(llava_arch=arch),
                "llava.model.builder": SimpleNamespace(load_pretrained_model=loader),
                "llava.model.multimodal_encoder.siglip_encoder": SimpleNamespace(
                    SigLipVisionTower=siglip
                ),
            }
            with (
                patch.dict(sys.modules, modules),
                self.assertRaisesRegex(RuntimeError, "original local load error"),
            ):
                load_llava_video(assets)
            self.assertIs(arch.build_vision_tower, original)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(siglip.call_args.args[0], assets["vision_tower"])
            self.assertTrue(siglip.call_args.kwargs["delay_load"])

    def test_independent_judge_does_not_inherit_parent_distributed_settings(self):
        inherited = {
            "RANK": "0",
            "WORLD_SIZE": "1",
            "MASTER_PORT": "23456",
            "CUDA_VISIBLE_DEVICES": "7",
            "HF_HUB_OFFLINE": "1",
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, inherited),
        ):
            output = Path(directory) / "scores.json"

            def compute(job, dimension):
                for key in ("RANK", "WORLD_SIZE", "MASTER_PORT", "LOCAL_RANK"):
                    self.assertNotIn(key, os.environ)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "7")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                return [0.5, []]

            with patch(
                "worldaakit.benchmarks.vbench2.score_dimension", side_effect=compute
            ):
                score_job({"output": str(output), "dimensions": ["Dynamic_Attribute"]})
            self.assertEqual(
                json.loads(output.read_text()), {"Dynamic_Attribute": [0.5, []]}
            )

    def test_cotracker_matches_official_v2_parameters_and_requires_local_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cotracker2.pth"
            path.write_bytes(b"weights")
            factory = MagicMock()
            with patch.dict(
                sys.modules,
                {"cotracker.predictor": SimpleNamespace(CoTrackerPredictor=factory)},
            ):
                load_cotracker2({"cotracker_checkpoint": str(path)})
                factory.assert_called_once_with(
                    checkpoint=str(path.resolve()), offline=True, v2=True, window_len=8
                )
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    load_cotracker2({"cotracker_checkpoint": str(path)})
                self.assertEqual(factory.call_count, 1)

    def test_all_content_modules_import_without_vbench_third_party(self):
        utils = SimpleNamespace(
            load_dimension_info=object,
            split_video_into_scenes=object,
            load_video=object,
        )
        modules = {
            "vbench2": None,
            "llava": SimpleNamespace(),
            "llava.mm_utils": SimpleNamespace(
                get_model_name_from_path=object,
                process_images=object,
                tokenizer_image_token=object,
            ),
            "llava.constants": SimpleNamespace(
                **{
                    key: 0
                    for key in (
                        "IMAGE_TOKEN_INDEX",
                        "DEFAULT_IMAGE_TOKEN",
                        "DEFAULT_IM_START_TOKEN",
                        "DEFAULT_IM_END_TOKEN",
                        "IGNORE_INDEX",
                    )
                }
            ),
            "llava.conversation": SimpleNamespace(
                conv_templates={}, SeparatorStyle=object
            ),
            "decord": SimpleNamespace(VideoReader=object, cpu=object),
            "torch": MagicMock(),
            "worldaakit.benchmarks._backends.vbench2._vendor.utils": utils,
        }
        with patch.dict(sys.modules, modules):
            for dimension in LLAVA_DIMENSIONS:
                name = f"worldaakit.benchmarks._backends.vbench2._vendor.{dimension.lower()}"
                sys.modules.pop(name, None)
                try:
                    scorer = importlib.import_module(name)
                    self.assertTrue(
                        callable(getattr(scorer, f"compute_{dimension.lower()}"))
                    )
                finally:
                    sys.modules.pop(name, None)

    def test_preflight_declares_all_local_assets(self):
        options = {
            "data": "/data",
            **{key: f"/weights/{key}" for key in ASSET_OPTIONS if key != "instance_base"},
        }
        benchmark = VBench2(options)
        requirements = benchmark.requirements_for_run()
        paths = next(value for key, value in requirements.items() if key.startswith("assets-"))["paths"]
        checks = " ".join(requirements[benchmark.runtime_id]["python_checks"])
        for key in ("vision_tower", "cotracker_checkpoint", "vgg19_checkpoint"):
            with self.subTest(asset=key):
                self.assertIn(f"/weights/{key}", paths)
                self.assertIn(f"/weights/{key}", checks)
