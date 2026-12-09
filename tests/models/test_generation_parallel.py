from __future__ import annotations

import ast
import copy
from pathlib import Path
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest

from worldaakit.benchmarks.vbench2 import judge_devices
from worldaakit.benchmarks.vbench2 import VBench2
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import read_json, write_json


class GenerationParallelTest(unittest.TestCase):
    def test_camera_replicas_load_local_weights_without_shared_hub_cache(self):
        path = (
            Path(__file__).parents[2]
            / "src/worldaakit/benchmarks/_backends/vbench2/_vendor/camera_motion.py"
        )
        node = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "CameraPredict"
        )
        active, maximum = 0, 0
        counter = threading.Lock()
        barrier = threading.Barrier(8)

        def load(assets):
            self.assertEqual(
                assets, {"cotracker_checkpoint": "/weights/cotracker2.pth"}
            )
            nonlocal active, maximum
            with counter:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.02)  # Independent local model loads can overlap.
            with counter:
                active -= 1
            return SimpleNamespace(to=lambda device: device)

        namespace = {"load_cotracker2": load}
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"),
            namespace,
        )

        def replica(index):
            barrier.wait(timeout=5)
            return namespace["CameraPredict"](
                index, {"cotracker_checkpoint": "/weights/cotracker2.pth"}
            ).model

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(replica, range(8))), list(range(8)))
        self.assertGreater(maximum, 1)

    def test_official_filtered_scorers_handle_zero_valid_videos(self):
        """Exercise the bundled functions with fake inference, without importing llava."""

        class Tensor:
            def __len__(self):
                return 64

            def cuda(self):
                return self

            def bfloat16(self):
                return self

            def unsqueeze(self, axis):
                return self

            def to(self, device):
                return self

        class Conversation:
            roles = ("user", "assistant")

            def append_message(self, role, text):
                pass

            def get_prompt(self):
                return "prompt"

        rows = [
            {
                "video_list": ["/video.mp4"],
                "auxiliary_info": ["Prerequisite?", "Physics?"],
            }
        ]
        for name in ("human_clothes", "mechanics", "thermotics", "material"):
            path = (
                Path(__file__).parents[2]
                / f"src/worldaakit/benchmarks/_backends/vbench2/_vendor/{name}.py"
            )
            tree = ast.parse(path.read_text())
            functions = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name in {"LLaVA_Video", f"compute_{name}"}
            ]
            for answer, expected in (("No", None), ("Yes", 1)):
                with self.subTest(dimension=name, answer=answer):
                    model = SimpleNamespace(
                        generate=lambda *args, **kwargs: None, eval=lambda: None
                    )
                    tokenizer = SimpleNamespace(
                        batch_decode=lambda *args, **kwargs: [answer]
                    )
                    processor = SimpleNamespace(
                        preprocess=lambda *args, **kwargs: {"pixel_values": Tensor()}
                    )
                    namespace = {
                        "copy": copy,
                        "tqdm": lambda items: items,
                        "load_video": lambda *args, **kwargs: (None, "0.0", 1.0),
                        "conv_templates": {"qwen_1_5": Conversation()},
                        "DEFAULT_IMAGE_TOKEN": "<image>",
                        "IMAGE_TOKEN_INDEX": -200,
                        "tokenizer_image_token": lambda *args, **kwargs: Tensor(),
                        "load_dimension_info": lambda *args, **kwargs: (None, rows),
                        "load_llava_video": lambda *args, **kwargs: (
                            tokenizer,
                            model,
                            processor,
                            128,
                        ),
                    }
                    exec(
                        compile(
                            ast.Module(body=functions, type_ignores=[]),
                            str(path),
                            "exec",
                        ),
                        namespace,
                    )
                    score, results = namespace[f"compute_{name}"](
                        "manifest", "cuda", {"llava": "/judge"}
                    )
                    self.assertEqual(score, expected)
                    self.assertEqual(
                        results,
                        [
                            {
                                "video_path": "/video.mp4",
                                "video_results": -1 if expected is None else 1,
                            }
                        ],
                    )

    def test_eight_judges_run_concurrently_and_merge_uneven_shards(self):
        cls = VBench2
        for dimension in ("Camera_Motion", "Mechanics"):
            filtered = dimension == "Mechanics"
            with (
                self.subTest(dimension=dimension),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                options = {
                    "data": directory,
                    "judge": directory,
                    "vision_tower": "/weights/siglip",
                    "cotracker_checkpoint": "/weights/cotracker2.pth",
                    "gpu": "0,1,2,3,4,5,6,7",
                }
                bench = cls({key: value for key, value in options.items() if key in cls.option_schema()})
                cases, predictions = [], []
                for index in range(17):
                    case_id = f"sample-{index}"
                    record = {
                        "prompt": f"prompt-{index}",
                        "vqa_list": [],
                        "first_frame": f"images/{case_id}.png",
                        "text_instruction": "A ball falls.",
                        "prompt_en": f"prompt-{index}",
                        "dimension": [dimension],
                    }
                    cases.append(
                        bench.case(
                            case_id,
                            inputs={"prompt": f"prompt-{index}"},
                            metadata={
                                "record": record,
                                "official_index": index,
                                "video_name": case_id,
                            },
                        )
                    )
                    kind = "video"
                    path = root / f"{case_id}.mp4"
                    path.write_bytes(b"fixture")
                    predictions.append(
                        ArtifactBundle(
                            case_id=case_id,
                            outputs={
                                kind: Artifact.file(f"core.{kind}", path),
                            },
                        )
                    )
                barrier = threading.Barrier(8)
                devices = []

                def call(target, job, **kwargs):
                    self.assertEqual(target, bench.scorer)
                    barrier.wait(timeout=5)
                    gpu = kwargs["environment"]["CUDA_VISIBLE_DEVICES"]
                    self.assertEqual(kwargs["environment"]["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(kwargs["environment"]["TRANSFORMERS_OFFLINE"], "1")
                    devices.append(gpu)
                    if True:
                        self.assertEqual(job["vision_tower"], "/weights/siglip")
                        self.assertEqual(
                            job["cotracker_checkpoint"], "/weights/cotracker2.pth"
                        )
                        rows = read_json(job["manifest"])
                        indices = [int(r["prompt_en"].split("-")[-1]) for r in rows]
                        self.assertEqual(job["dimensions"], [dimension])
                        scores = [
                            {
                                "video_path": r["video_list"][0],
                                "video_results": -1
                                if filtered and i > 1
                                else int(i == 0),
                            }
                            for i, r in zip(indices, rows, strict=True)
                        ]
                        valid = [
                            r["video_results"]
                            for r in scores
                            if r["video_results"] != -1
                        ]
                        raw = {
                            dimension: [
                                sum(valid) / len(valid) if valid else None,
                                scores,
                            ]
                        }
                    self.assertTrue(all(i % 8 == int(gpu) for i in indices))
                    write_json(job["output"], raw)
                    return raw

                context = SimpleNamespace(
                    run_dir=root / "run",
                    call=call,
                    model_spec=SimpleNamespace(id="fixture"),
                )
                result = bench.evaluate(tuple(cases), tuple(predictions), context)
                self.assertEqual(sorted(devices), [str(i) for i in range(8)])
                raw = read_json(root / "run/official" / bench.id / "raw.json")
                if True:
                    self.assertAlmostEqual(
                        result.metrics[dimension], 0.5 if filtered else 1 / 17
                    )
                    self.assertEqual(
                        [Path(r["video_path"]).stem for r in raw[dimension][1]],
                        [c.id for c in cases],
                    )

    def test_gpu_option_rejects_empty_and_duplicate_devices(self):
        self.assertEqual(judge_devices({"gpu": 0}), ["0"])
        self.assertEqual(judge_devices({"gpu": [2, 5]}), ["2", "5"])
        for value in ("", "0,", "0,0", []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                judge_devices({"gpu": value})



if __name__ == "__main__":
    unittest.main()
