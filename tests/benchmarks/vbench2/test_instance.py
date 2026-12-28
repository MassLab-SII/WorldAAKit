from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from worldaakit.benchmarks._backends.vbench2._vendor._assets import ASSET_OPTIONS
from worldaakit.benchmarks._backends.vbench2._vendor._models import (
    INSTANCE_MODEL_ID,
    INSTANCE_MODEL_TYPE,
    INSTANCE_SYSTEM,
    INSTANCE_TEMPLATE,
    instance_assets,
)
from worldaakit.benchmarks.vbench2 import (
    VBench2,
)
from worldaakit.io import write_json


class InstanceTest(unittest.TestCase):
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
