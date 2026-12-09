from __future__ import annotations

import ast
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch


class VBenchAnatomyTest(unittest.TestCase):
    def test_models_root_supplies_lvis_path_for_preflight_and_scoring(self):
        from worldaakit.benchmarks.vbench2 import VBench2

        options = {
            "data": "/data",
            "yolo_checkpoint": "/weights/yolo.pth",
            "anatomy_human_checkpoint": "/weights/human.pth",
            "anatomy_face_checkpoint": "/weights/face.pth",
            "anatomy_hand_checkpoint": "/weights/hand.pth",
        }
        benchmark = VBench2(options)
        benchmark.dimensions = ("Human_Anatomy",)
        inferred = "/models/VBench2/YOLO-World/data"
        with patch.dict(os.environ, {"WORLDAAKIT_MODELS": "/models"}):
            assets = benchmark.assets()
            self.assertEqual(assets["anatomy_data_root"], inferred)
            self.assertEqual(assets["clip"], "/models/openai/clip-vit-base-patch32")
            requirements = benchmark.requirements_for_run()
            self.assertIn(
                inferred, next(value for key, value in requirements.items() if key.startswith("assets-"))["paths"]
            )
            self.assertIn(
                inferred, " ".join(requirements[benchmark.runtime_id]["python_checks"])
            )
            self.assertNotIn("anatomy_data_root", options)
            benchmark.options["anatomy_data_root"] = "/explicit/lvis"
            self.assertEqual(benchmark.assets()["anatomy_data_root"], "/explicit/lvis")

    @patch.dict(os.environ, {"WORLDAAKIT_MODELS": ""})
    def test_preflight_reports_missing_asset_as_configuration_error(self):
        from worldaakit.benchmarks.vbench2 import VBench2

        benchmark = VBench2({"data": "/data", "anatomy_data_root": None})
        benchmark.dimensions = ("Human_Anatomy",)
        with patch.dict(os.environ, {"VBENCH2_ANATOMY_DATA_ROOT": ""}):
            with self.assertRaisesRegex(ValueError, "requires anatomy_data_root"):
                benchmark.requirements_for_run()

    def test_detector_initialization_preserves_official_default_palette(self):
        source = (
            Path(__file__).parents[2]
            / "src/worldaakit/benchmarks/_backends/vbench2/_vendor/_anatomy/detect.py"
        )
        detector = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "Detector"
        )
        initializer = next(
            node
            for node in detector.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        config = SimpleNamespace(
            test_dataloader=SimpleNamespace(
                dataset=SimpleNamespace(
                    pipeline=[SimpleNamespace(type="LoadImageFromFile")]
                )
            )
        )

        def init_detector(config_file, weight_file, *, palette="none", device):
            self.assertEqual(palette, "none")
            return SimpleNamespace(cfg=config)

        initialize = MagicMock(side_effect=init_detector)
        compose = MagicMock()
        namespace = {"init_detector": initialize, "Compose": compose}
        exec(
            compile(
                ast.Module(body=[initializer], type_ignores=[]), str(source), "exec"
            ),
            namespace,
        )
        instance = SimpleNamespace()
        namespace["__init__"](
            instance, "official-config", "official-weights", device="cuda:2"
        )
        self.assertEqual(
            initialize.call_args_list,
            [
                call(
                    "official-config",
                    "official-weights",
                    device="cuda:2",
                )
            ]
            * 2,
        )
        pipeline = config.test_dataloader.dataset.pipeline
        self.assertEqual(pipeline[0].type, "mmdet.LoadImageFromNDArray")
        compose.assert_called_once_with(pipeline)

    def test_config_changes_only_local_asset_paths_and_requires_lvis_files(self):
        from worldaakit.benchmarks._backends.vbench2._vendor._models import local_file, local_model

        source = (
            Path(__file__).parents[2]
            / "src/worldaakit/benchmarks/_backends/vbench2/_vendor/human_anatomy.py"
        )
        function = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "detector_config"
        )
        dataset = SimpleNamespace(
            dataset=SimpleNamespace(
                type="YOLOv5LVISV1Dataset",
                data_root="upstream",
                ann_file="lvis/lvis_v1_minival_inserted_image_name.json",
            ),
            class_text_path="upstream",
            pipeline=["official-pipeline"],
            type="MultiModalDataset",
        )
        config = SimpleNamespace(
            model=SimpleNamespace(
                backbone=SimpleNamespace(
                    text_model=SimpleNamespace(model_name="upstream")
                )
            ),
            test_dataloader=SimpleNamespace(dataset=dataset),
        )
        namespace = {
            "Path": Path,
            "os": os,
            "__file__": str(source),
            "local_file": local_file,
            "local_model": local_model,
        }
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
            namespace,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            clip = root / "clip"
            clip.mkdir()
            (clip / "config.json").write_text("{}")
            (clip / "model.safetensors").write_bytes(b"weights")
            options = {"clip": str(clip), "anatomy_data_root": str(root / "data")}
            fake_config = SimpleNamespace(
                Config=SimpleNamespace(fromfile=MagicMock(return_value=config))
            )
            with patch.dict(sys.modules, {"mmengine.config": fake_config}):
                with self.assertRaisesRegex(FileNotFoundError, "LVIS annotations"):
                    namespace["detector_config"](options)
                annotations = root / "data/coco" / dataset.dataset.ann_file
                annotations.parent.mkdir(parents=True)
                annotations.write_text("{}")
                with self.assertRaisesRegex(FileNotFoundError, "LVIS class texts"):
                    namespace["detector_config"](options)
                texts = root / "data/texts/lvis_v1_class_texts.json"
                texts.parent.mkdir(parents=True)
                texts.write_text('[ ["human"] ]')
                self.assertIs(namespace["detector_config"](options), config)
            self.assertEqual(dataset.dataset.data_root, str(root / "data/coco"))
            self.assertEqual(dataset.class_text_path, str(texts))
            self.assertEqual(
                dataset.dataset.ann_file,
                "lvis/lvis_v1_minival_inserted_image_name.json",
            )
            self.assertEqual(dataset.dataset.type, "YOLOv5LVISV1Dataset")
            self.assertEqual(dataset.type, "MultiModalDataset")
            self.assertEqual(dataset.pipeline, ["official-pipeline"])


if __name__ == "__main__":
    unittest.main()
