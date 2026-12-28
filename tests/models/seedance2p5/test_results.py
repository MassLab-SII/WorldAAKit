from __future__ import annotations

import io
import json
import time
from pathlib import Path
from unittest.mock import Mock, patch

from worldaakit.adapter import BenchmarkAdapter, Deferred
from worldaakit.api.driver import GenerationRejected, SubmissionPolicy, SubmissionStopped
from worldaakit.io import read_json
from worldaakit.models.seedance2p5 import Seedance2p5, inspect_video
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner

from .support import SeedanceCase, response


class ResultTest(SeedanceCase):
    def test_poll_terminal_failure_and_timeout_preserve_task(self):
        operation = self.operation()
        self.model._deadlines[operation.id] = time.monotonic() - 1
        with self.assertRaises(TimeoutError):
            self.model.poll(operation)
        self.assertEqual(
            read_json(operation.metadata["checkpoint"])["operation"]["id"], operation.id
        )
        self.model._deadlines.clear()
        self.model._http.opener.open.return_value = response(
            {"status": "FAILED", "fail_reason": "rejected"}
        )
        failed = self.model.poll(operation)
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.model.collect(failed)

    def test_failed_task_retries_only_on_later_run_and_keeps_receipt(self):
        self.model.options["retry_failed_samples"] = True
        operation = self.operation()
        self.model._http.opener.open.return_value = response({
            "status": "FAILED", "fail_reason": "The service encountered an unexpected internal error.",
        })
        failed = self.model.poll(operation)
        checkpoint = Path(operation.metadata["checkpoint"])
        original = checkpoint.read_bytes()
        self.model._http.opener.open.reset_mock()
        self.assertEqual(self.model.submit(self.request()), failed)
        self.model._http.opener.open.assert_not_called()
        self.context.run_dir = self.root / "next-run"
        self.model.submission_policy = SubmissionPolicy(0, 0)
        with self.assertRaises(SubmissionStopped):
            self.model.submit(self.request())
        self.assertEqual(checkpoint.read_bytes(), original)
        self.assertFalse(list(self.root.rglob("operation.failed-*.json")))
        self.model.submission_policy = SubmissionPolicy(0)
        self.model._http.opener.open.return_value = response({"task_id": "retried-task"})
        retried = self.model.submit(self.request())
        self.assertEqual(retried.id, "retried-task")
        self.assertEqual(Path(retried.metadata["previous_failed_receipt"]).read_bytes(), original)
        self.assertEqual(self.model.submit(self.request()).id, retried.id)
        self.model._http.opener.open.assert_called_once()

    def test_retry_policy_never_resubmits_cached_moderation_or_completed_tasks(self):
        self.model.options["retry_failed_samples"] = True
        operation = self.operation()
        self.model._http.opener.open.return_value = response({
            "status": "FAILED", "fail_reason": {"code": "OutputVideoSensitiveContentDetected"},
        })
        rejected = self.model.poll(operation)
        self.context.run_dir = self.root / "next-run"
        self.model._http.opener.open.reset_mock()
        self.assertEqual(self.model.submit(self.request()), rejected)
        self.model._http.opener.open.assert_not_called()
        with self.assertRaises(GenerationRejected):
            self.model.collect(rejected)
        completed = self.completed(self.operation(case="success"))
        self.model._http.opener.open.reset_mock()
        self.assertEqual(self.model.submit(self.request(case="success")), completed)
        self.model._http.opener.open.assert_not_called()

    def test_failed_task_retry_preserves_evidence_after_ambiguous_post(self):
        self.model.options.update(retry_failed_samples=True, retry_unknown_submissions=True)
        operation = self.operation()
        self.model._http.opener.open.return_value = response({"status": "FAILED", "fail_reason": "internal error"})
        self.model.poll(operation)
        checkpoint = Path(operation.metadata["checkpoint"])
        original = checkpoint.read_bytes()
        self.context.run_dir = self.root / "next-run"
        self.model._http.opener.open.reset_mock()
        self.model._http.opener.open.side_effect = OSError("Lost response")
        with self.assertRaisesRegex(RuntimeError, "transport error"):
            self.model.submit(self.request())
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()
        (backup,) = self.root.rglob("operation.failed-*.json")
        self.assertEqual(backup.read_bytes(), original)
        self.assertTrue(read_json(checkpoint)["submission_pending"])

    def test_retry_policy_supersedes_timeout_exclusions_and_validates_option(self):
        with self.assertRaisesRegex(ValueError, "retry_failed_samples"):
            Seedance2p5({"retry_failed_samples": "true"})
        options = {"retry_failed_samples": True, "skip_timeouts": True}
        for failure in (TimeoutError("timed out"), "Seedance POST transport error: timed out"):
            self.assertIsInstance(Seedance2p5.classify(failure, options=options), Deferred)

    def test_collect_records_reported_parameters_and_duration_mismatch(self):
        for nested in (True, False):
            operation = self.completed(
                self.operation(case=str(nested), duration=5), nested=nested
            )
            media = {"duration_seconds": 10.08, "width": 1280, "height": 720}
            with patch.object(self.model, "_download", return_value=media):
                bundle = self.model.collect(operation)
            self.assertEqual(bundle.provenance["reported_parameters"]["duration"], 10)
            self.assertEqual(
                bundle.provenance["parameter_mismatches"]["duration"],
                {"requested": 5, "reported": 10},
            )
            self.assertEqual(bundle.provenance["media"], media)
            self.assertEqual(bundle.usage["completion_tokens"], 100)

    def test_download_never_sends_key_to_upstream_and_removes_partial_files(self):
        self.model._http.opener.open.return_value = io.BytesIO(b"video-bytes")
        output = self.root / "video.mp4"
        with patch(
            "worldaakit.models.seedance2p5.inspect_video",
            return_value={"decoded_frames": 24},
        ):
            self.model._download("https://media.example/video.mp4", output)
        req = self.model._http.opener.open.call_args.args[0]
        self.assertIsNone(req.get_header("Authorization"))
        self.assertEqual(output.read_bytes(), b"video-bytes")
        self.assertFalse(output.with_suffix(".part").exists())

    def test_corrupt_download_is_not_cached(self):
        self.model._http.opener.open.return_value = io.BytesIO(b"not-a-video")
        output = self.root / "video.mp4"
        with self.assertRaises(Exception):
            self.model._download("https://media.example/video.mp4", output)
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix(".part").exists())

    def test_real_media_decoder_reports_actual_duration(self):
        import av

        video = self.root / "valid.mp4"
        with av.open(str(video), "w") as container:
            stream = container.add_stream("mpeg4", rate=24)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for _ in range(24):
                frame = av.VideoFrame(64, 48, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        result = inspect_video(video)
        self.assertEqual(result["decoded_frames"], 24)
        self.assertEqual(result["width"], 64)
        self.assertEqual(result["fps"], 24)
        self.assertAlmostEqual(result["duration_seconds"], 1)

    def test_framework_runs_async_adapter_scores_artifact_and_reuses_generation(self):
        class VideoBench(BenchmarkAdapter):
            id = "seedance-fixture"
            protocol = "generation.text_to_video"
            inputs = {"prompt": "core.text"}
            outputs = {"video": "core.video"}

            def cases(self, context):
                yield self.case(
                    "cat",
                    inputs={"prompt": "a cat"},
                    parameters={"steps": 50, "frames": 49},
                )

            def evaluate(self, cases, predictions, context):
                assert Path(predictions[0].outputs["video"].uri).is_file()
                return {"coverage": len(predictions) / len(cases)}

        registry = Registry()
        registry.register_model(Seedance2p5, source="test")
        registry.register_benchmark(VideoBench, source="test")
        opener = Mock()
        opener.open.side_effect = [
            response({"task_id": "framework-task", "status": "queued"}),
            response(
                {
                    "task_id": "framework-task",
                    "status": "SUCCESS",
                    "result_url": "https://media.example/video.mp4",
                }
            ),
        ]

        def download(_model, url, destination):
            destination.write_bytes(b"fixture-video")
            return {"decoded_frames": 24, "duration_seconds": 1}

        def run():
            return EvaluationRunner(
                model=Seedance2p5.id,
                benchmark=VideoBench.id,
                registry=registry,
                model_options={},
                output_dir=self.root / "integration",
            ).run()

        with (
            patch(
                "worldaakit.api.http.urllib.request.build_opener", return_value=opener
            ),
            patch.object(Seedance2p5, "_download", download),
        ):
            first = run()
            self.assertTrue(first["success"])
            self.assertEqual(first["metrics"], {"coverage": 1})
            self.assertNotIn("file-secret", json.dumps(first))
            again = run()
            self.assertTrue(again["success"])
            self.assertEqual(again["stages"]["predict"]["status"], "cached")
            self.assertEqual(opener.open.call_count, 2)
