from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.integration

DEPENDENCIES = ("cv2", "numpy", "pandas", "joblib", "PIL", "tqdm")


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in DEPENDENCIES),
    "Physics-IQ evaluator dependencies are optional in the framework environment",
)
class PhysicsIQBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np
        import pandas as pd
        from worldaakit.benchmarks._backends.physics_iq._evaluator import run_physics_iq
        from worldaakit.benchmarks._backends.physics_iq._evaluator.calculate_iq_score import VIEWS

        cls.cv2, cls.np, cls.pd = cv2, np, pd
        cls.scorer = run_physics_iq
        cls.views = VIEWS

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_original_rounding_and_verified_view_aggregation_match_pinned_upstream(self):
        # Reference values computed independently with the untouched upstream
        # d3f3de16a9c66b4d3bfd6bdb5518570e8b72ad48 implementation.
        rows = []
        for scenario in range(2):
            row = {"scenario": f"demo-{scenario}.mp4"}
            for view_index, view in enumerate(self.views):
                iou = .2 + .1 * scenario + .15 * view_index
                values = {
                    "spatial_iou_v1": iou,
                    "weighted_spatial_iou_v1": iou + .05,
                    "spatiotemporal_iou_v1": [iou - .1, iou + .1],
                    "v1_mse": [.04 + .03 * view_index, .08 + .02 * scenario],
                    "variance_spatial": .6 - .1 * view_index,
                    "variance_weighted_spatial": .7 - .1 * scenario,
                    "variance_spatiotemporal_iou": [.55, .65 - .1 * view_index],
                    "variance_mse": [.02 + .01 * view_index, .04 + .01 * scenario],
                }
                row.update({f"{key}_{view}": value for key, value in values.items()})
            rows.append(row)
        self.pd.DataFrame(rows).to_csv(self.root / "reference.csv", index=False)
        self.scorer.process_directory(str(self.root))
        scores = json.loads((self.root / "reference_metrics.json").read_text())
        self.assertEqual(scores["final_score_origround"], 69.74)
        self.assertAlmostEqual(scores["final_score_view"], 0.65349435274417)
        self.assertAlmostEqual(scores["score_mse"], 0.0425)
        self.assertAlmostEqual(scores["score_mse_view"], 0.4719500196700903)
        self.assertFalse(list(self.root.glob("*.pdf")))

    def test_incomplete_cache_is_not_accepted_by_comparing_it_to_itself(self):
        cached = self.root / "cached"
        cached.mkdir()
        (cached / "present.mp4").touch()
        with self.assertRaisesRegex(FileNotFoundError, "missing.mp4"):
            self.scorer.validate_folder_files_exist(
                str(cached), {"present.mp4", "missing.mp4"}, "Real videos for FPS 16"
            )

    def test_incomplete_masks_are_rebuilt_and_failed_generation_is_rejected(self):
        cache = self.root / "video-masks" / "real" / "16FPS"
        cache.mkdir(parents=True)
        (cache / "present.mp4").touch()
        with patch.object(self.scorer, "generate_binary_masks") as generate:
            with self.assertRaisesRegex(FileNotFoundError, "missing.mp4"):
                self.scorer.ensure_binary_mask_structure(
                    "inputs", 16, {"present.mp4", "missing.mp4"}, True, str(self.root)
                )
        generate.assert_called_once()

    def test_missing_generated_video_is_rejected_before_scoring(self):
        generated = self.root / "generated"
        generated.mkdir()
        (generated / "0001_demo.mp4").touch()
        with self.assertRaisesRegex(AssertionError, "expected 198"):
            self.scorer.validate_generations(str(generated))

    def _write_video(self, path, offset, *, fps=30, frames=150, motion_period=10):
        writer = self.cv2.VideoWriter(
            str(path), self.cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32)
        )
        if not writer.isOpened():
            self.skipTest("OpenCV mp4v encoder is unavailable")
        for frame_index in range(frames):
            frame = self.np.zeros((32, 32, 3), dtype=self.np.uint8)
            left = 3 + (frame_index // motion_period + offset) % 15
            frame[10:22, left:left + 10] = 230
            writer.write(frame)
        writer.release()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_trim_preserves_frame_rate_dimensions_and_source_video(self):
        source = self.root / "source"
        source.mkdir()
        video = source / "0001_demo.mp4"
        self._write_video(video, 0, fps=16, frames=81)
        original = video.read_bytes()
        output = self.root / "trimmed"
        self.scorer.prepare_generations(str(source), str(output), 16)
        target = output / video.name
        self.assertEqual(video.read_bytes(), original)
        self.assertAlmostEqual(self.scorer.get_video_duration(str(target)), 5)
        capture = self.cv2.VideoCapture(str(target))
        self.assertEqual(capture.get(self.cv2.CAP_PROP_FRAME_COUNT), 80)
        self.assertEqual(capture.get(self.cv2.CAP_PROP_FPS), 16)
        self.assertEqual(capture.get(self.cv2.CAP_PROP_FRAME_WIDTH), 32)
        self.assertEqual(capture.get(self.cv2.CAP_PROP_FRAME_HEIGHT), 32)
        capture.release()
        self.assertFalse(target.is_symlink())
        linked = self.root / "linked"
        self.scorer.prepare_generations(str(output), str(linked), 16)
        self.assertTrue((linked / video.name).is_symlink())
        self.assertEqual((linked / video.name).read_bytes(), target.read_bytes())

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe required")
    def test_short_video_is_rejected_without_stretching_or_padding(self):
        source = self.root / "source"
        source.mkdir()
        video = source / "0001_demo.mp4"
        self._write_video(video, 0, fps=16, frames=79)
        original = video.read_bytes()
        with self.assertRaisesRegex(ValueError, "shorter than 5 seconds"):
            self.scorer.prepare_generations(str(source), str(self.root / "output"), 16)
        self.assertEqual(video.read_bytes(), original)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_cpu_video_scoring_keeps_dataset_read_only_and_recomputes_run_masks(self):
        # Three views of one scenario exercise the real video/mask/CSV/JSON path.
        # Only cohort size is replaced. Trim, 30-to-16FPS resampling, video
        # decoding, mask generation and metric computation are all real.
        data = self.root / "dataset"
        original = data / "split-videos" / "testing" / "30FPS"
        original.mkdir(parents=True)
        generated = self.root / "generated"
        generated.mkdir()
        descriptions = self.root / "descriptions.csv"
        rows = []
        for index, view in enumerate(self.views, start=1):
            for take, identifier in ((1, index), (2, index + 198)):
                scenario = f"{identifier:04d}_{view}_take-{take}_demo.mp4"
                filename = f"{identifier:04d}_testing-videos_30FPS_{view}_take-{take}_demo.mp4"
                # Distinct trajectories give the official variance denominator
                # a non-zero value even after mask morphology and downsampling.
                self._write_video(original / filename, (take - 1) * 6, motion_period=take)
                rows.append({"scenario": scenario})
            self._write_video(generated / f"{index:04d}_{view}_demo.mp4", 2, fps=16, frames=81, motion_period=1)
        with descriptions.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["scenario"])
            writer.writeheader()
            writer.writerows(rows)
        before = {path.relative_to(data): path.stat().st_mtime_ns for path in data.rglob("*")}
        payload = {
            "generated": str(generated), "data": str(data),
            "descriptions": str(descriptions), "results": str(self.root / "results"),
            "benchmark_folder": "physics-IQ-benchmark-verified", "n_process": 0,
        }
        validate = self.scorer.validate_generations
        caches = []
        ensure_masks = self.scorer.ensure_binary_mask_structure

        def capture_masks(**kwargs):
            caches.append(Path(kwargs["gt_folder"]))
            self.assertTrue(Path(kwargs["gt_folder"]).is_relative_to(self.root / "results"))
            return ensure_masks(**kwargs)

        with (
            patch.object(self.scorer, "validate_generations", side_effect=lambda folder: validate(folder, num_videos=3)),
            patch.object(self.scorer, "ensure_binary_mask_structure", side_effect=capture_masks),
            patch.object(self.scorer, "process_videos", wraps=self.scorer.process_videos) as process,
        ):
            prediction_bytes = {p.name: p.read_bytes() for p in generated.glob("*.mp4")}
            first = self.scorer.evaluate(payload)
            self.assertEqual(prediction_bytes, {p.name: p.read_bytes() for p in generated.glob("*.mp4")})
            self._write_video(generated / "0001_perspective-left_demo.mp4", 5, fps=16, frames=81, motion_period=1)
            second = self.scorer.evaluate(payload)
        self.assertEqual(process.call_count, 2)
        self.assertNotEqual(caches[0], caches[2])
        self.assertTrue(all(not path.exists() for path in caches))
        after = {path.relative_to(data): path.stat().st_mtime_ns for path in data.rglob("*")}
        self.assertEqual(before, after)
        self.assertTrue(all(self.np.isfinite(value) for value in first.values()))
        self.assertNotEqual(first["final_score_view"], second["final_score_view"])
        results = self.root / "results" / "physics-IQ-benchmark-verified" / "results"
        self.assertTrue((results / "generated.csv").is_file())
        self.assertTrue((results / "generated_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
