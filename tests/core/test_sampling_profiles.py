from __future__ import annotations

import sys
import tempfile
import unittest
from model_fixtures import as_request
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from worldaakit.benchmarks.vbench2 import ALL_DIMENSIONS, VBench2
from worldaakit.io import write_json
from worldaakit.models import wan2_2 as wan22


class SamplingProfileTest(unittest.TestCase):
    def test_vbench_repeats_preserve_rubric_and_have_reproducible_distinct_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {"prompt_en": dim, "dimension": [dim], "auxiliary_info": ["question"]}
                for dim in ALL_DIMENSIONS
            ]
            write_json(root / "vbench2/VBench2_full_info.json", rows)
            options = {"data": str(root), "samples_per_prompt": 3, "seed": 42}
            full = list(VBench2(options).cases(None))
            repeated = list(VBench2(options).cases(None))
            short = list(VBench2({**options, "limit": 8}).cases(None))
            self.assertEqual(full, repeated)
            self.assertEqual(short, full[:8])
            total = 3 * (len(ALL_DIMENSIONS) - 1) + 20
            self.assertEqual(len({case.id for case in full}), total)
            self.assertEqual(len({case.parameters["seed"] for case in full}), total)
            per_prompt = defaultdict(list)
            for case in full:
                per_prompt[case.metadata["official_index"]].append(case)
                self.assertEqual(
                    case.metadata["record"]["auxiliary_info"], ["question"]
                )
            self.assertEqual(
                sorted(len(cases) for cases in per_prompt.values()),
                [3] * (len(ALL_DIMENSIONS) - 1) + [20],
            )
            self.assertEqual(
                [case.metadata["record"]["dimension"][0] for case in short],
                list(ALL_DIMENSIONS[:8]),
            )
            legacy = list(VBench2({"data": str(root)}).cases(None))
            self.assertEqual(len(legacy), len(ALL_DIMENSIONS) - 1 + 20)
            self.assertTrue(
                all(
                    case.parameters["seed"] == 42
                    for case in legacy
                    if case.metadata["record"]["dimension"] != ["Diversity"]
                )
            )
            self.assertEqual(legacy[0].id, "vbench2-0000")
            for invalid in (0, -1, True, 1.5, "3"):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    list(
                        VBench2(
                            {**options, "samples_per_prompt": invalid}
                        ).cases(None)
                    )

    def test_wan_aspect_ratio_and_model_specific_alignment(self):
        # Table 22 reports these modal landscape sizes, not fixed image shapes.
        self.assertEqual(
            wan22._output_size(1920, 1080, 1280 * 704, 32, mode="floor"), (1248, 704)
        )
        self.assertEqual(
            wan22._output_size(1920, 1080, 832 * 480, 16, mode="floor"), (832, 464)
        )
        self.assertEqual(
            wan22._output_size(1080, 1920, 832 * 480, 16, mode="floor"), (464, 832)
        )
        self.assertEqual(wan22._output_size(1280, 704, 1280 * 704), (1280, 704))
        with self.assertRaisesRegex(ValueError, "resize_mode"):
            wan22._output_size(1920, 1080, 832 * 480, mode="typo")

    def test_wan_scheduler_overrides_reach_pipeline_and_do_not_leak(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            Image.new("RGB", (1920, 1080)).save(image)
            pipeline = MagicMock()
            pipeline.vae_scale_factor_spatial = 8
            pipeline.transformer.config.patch_size = (1, 2, 2)
            native_scheduler = pipeline.scheduler
            pipeline.return_value.frames = [["frame"]]
            loader = SimpleNamespace(from_pretrained=MagicMock(return_value=pipeline))
            scheduler = MagicMock()
            modules = {
                "torch": SimpleNamespace(
                    float32="fp32",
                    bfloat16="bf16",
                    cuda=MagicMock(),
                    Generator=MagicMock(),
                ),
                "diffusers": SimpleNamespace(
                    AutoencoderKLWan=loader,
                    WanPipeline=loader,
                    WanImageToVideoPipeline=loader,
                    UniPCMultistepScheduler=scheduler,
                ),
                "diffusers.utils": SimpleNamespace(
                    export_to_video=lambda frames, path, **kwargs: Path(
                        path
                    ).write_bytes(b"video")
                ),
            }
            seen = []
            pipeline.side_effect = lambda **kwargs: (
                seen.append(pipeline.scheduler) or SimpleNamespace(frames=[["frame"]])
            )
            requests = [
                {
                    "endpoint": "i2v",
                    "inputs": {
                        "prompt": {"data": "prompt"},
                        "image": {"uri": str(image)},
                    },
                    "parameters": {
                        "max_area": 832 * 480,
                        "resize_mode": "floor",
                        **params,
                    },
                    "output_path": str(Path(directory) / f"{i}.mp4"),
                }
                for i, params in enumerate(
                    (
                        {"solver": "unipc", "shift": 12.0},
                        {"solver": "unipc", "shift": 5.0},
                        {},
                    )
                )
            ]
            job = {
                "model": {"checkpoint": "/weights", "options": {}},
                "requests": requests,
            }
            with (
                patch.dict(sys.modules, modules),
            ):
                model = wan22.Wan22TI2V5B({"checkpoint": job["model"]["checkpoint"], **job["model"]["options"]})
                generate = model._load_generator(as_request(job["requests"][0]))
                for item in job["requests"]:
                    generate(as_request(item), Path(item["output_path"]))
            calls = scheduler.from_config.call_args_list
            self.assertEqual([call.kwargs["flow_shift"] for call in calls], [12.0, 5.0])
            for call in calls:
                self.assertIs(call.args[0], native_scheduler.config)
                self.assertEqual(call.kwargs["prediction_type"], "flow_prediction")
                self.assertIs(call.kwargs["use_flow_sigmas"], True)
            self.assertIs(seen[-1], native_scheduler)
            self.assertEqual(pipeline.call_args.kwargs["image"].size, (832, 464))
            self.assertEqual(pipeline.call_args.kwargs["width"], 832)
            self.assertEqual(pipeline.call_args.kwargs["height"], 464)

    def test_wan_rejects_unsupported_scheduler_settings(self):
        self.assertIsNone(wan22.scheduler_options({}))
        for params in ({"solver": "typo"}, {"shift": 0}, {"shift": float("nan")}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                wan22.scheduler_options(params)


if __name__ == "__main__":
    unittest.main()
