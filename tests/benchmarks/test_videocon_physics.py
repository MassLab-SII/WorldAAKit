from __future__ import annotations
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, Request

from evaluation_fixtures import FakeContext, touch
from worldaakit.benchmarks._backends.dreamgenbench.physics_judge import VideoConPhysics


class VideoConRecoveryTest(unittest.TestCase):
    def test_single_gpu_is_an_id_and_gpus_takes_precedence(self):
        for options, expected in (({"gpu": 0}, ["0"]), ({"gpu": 3}, ["3"]),
                                  ({"gpu": 3, "gpus": "2,5"}, ["2", "5"]), ({}, [None])):
            with self.subTest(options=options):
                model = VideoConPhysics(options)
                request = SimpleNamespace(inputs={"videos": [None, None],
                                                  "captions": Artifact.value("core.json", ["a", "b"])})
                calls = []

                def batch(request, indices, gpu):
                    calls.append(gpu)
                    return [0.5] * len(indices), Path("/fixture.csv")

                with patch.object(model, "_batch", side_effect=batch):
                    result = model.predict(request)
                self.assertCountEqual(calls, expected)
                self.assertEqual(result["probabilities"], [0.5, 0.5])

    def test_only_incomplete_batches_rerun_and_gpu_mask_applies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            interrupted = {"once": True}

            def command(arguments, kwargs):
                if not arguments[0].endswith("entailment_inference.py"):
                    return
                gpu = kwargs["environment"]["CUDA_VISIBLE_DEVICES"]
                calls.append(gpu)
                source = Path(FakeContext.flag(arguments, "--input_csv")).with_name("input.csv")
                with source.open(newline="") as handle:
                    videos = list(csv.reader(handle))[1:]
                path = Path(FakeContext.flag(arguments, "--output_csv"))
                # The official evaluator appends; every attempted path must be fresh.
                self.assertFalse(path.exists())
                with path.open("a", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerows((row[0], "physics prompt", 0.8) for row in videos)
                if gpu == "5" and interrupted["once"]:
                    interrupted["once"] = False
                    raise RuntimeError("interrupted batch")

            context = FakeContext(root / "run-1", command)
            model = VideoConPhysics({"checkpoint": str(root / "checkpoint"), "gpus": "2,5"})
            model.start(context)
            request = Request(id="batch", case_id="split", endpoint="default", inputs={
                "videos": tuple(Artifact.file("core.video", touch(root / f"v{i}.mp4", str(i).encode()))
                                for i in range(4)),
                "captions": Artifact.value("core.json", ["move"] * 4),
            }, outputs=("probabilities", "tables"))
            with patch.object(ModelAdapter, "source_path", return_value=root / "repo"):
                with self.assertRaisesRegex(RuntimeError, "interrupted batch"):
                    model.invoke(request)
                self.assertEqual(sorted(calls), ["2", "5"])
                answer = model.invoke(request)
                self.assertEqual(answer.outputs["probabilities"].data, [0.8] * 4)
                self.assertEqual(calls.count("2"), 1)
                self.assertEqual(calls.count("5"), 2)
                model.invoke(request)
                self.assertEqual(len(calls), 3)
                # Changed input content invalidates only its batch.
                (root / "v0.mp4").write_bytes(b"changed")
                model.invoke(request)
                self.assertEqual(calls.count("2"), 2)
                context.reuse_results = False
                model.invoke(request)
                self.assertEqual(len(calls), 6)

    def test_nonfinite_duplicate_or_incomplete_scores_are_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            for rows in ([["a", "p", "nan"]], [["a", "p", 0.2], ["a", "p", 0.3]], []):
                with path.open("w", newline="") as handle:
                    csv.writer(handle).writerows(rows)
                with self.assertRaises(ValueError):
                    VideoConPhysics.probabilities(path, ["a", "b"] if len(rows) == 2 else ["a"])
