from __future__ import annotations

import fcntl
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image

from worldaakit.adapter import Excluded
from worldaakit.api.driver import GenerationPending, SubmissionPolicy, SubmissionStopped
from worldaakit.io import read_json, write_json
from worldaakit.models.seedance2p5 import Seedance2p5

from .support import SeedanceCase, response


class RecoveryTest(SeedanceCase):
    def test_resume_reuses_persisted_task_across_run_directories(self):
        operation = self.operation()
        self.model.start(
            SimpleNamespace(**{**vars(self.context), "run_dir": self.root / "run2"})
        )
        self.model._http.opener = Mock()
        resumed = self.model.submit(self.request())
        self.assertEqual(operation.id, resumed.id)
        self.model._http.opener.open.assert_not_called()

    def test_random_seed_repeats_have_separate_receipts(self):
        first = self.operation(case="repeat-1")
        second = self.operation(case="repeat-2")
        self.assertNotEqual(first.metadata["checkpoint"], second.metadata["checkpoint"])

    def test_changed_reference_pixels_invalidate_task_cache(self):
        request = self.request("i2v")
        self.model._http.opener.open.return_value = response({"task_id": "image-first"})
        first = self.model.submit(request)
        Image.new("RGB", (640, 360), "blue").save(self.image)
        self.model._http.opener.open.return_value = response({"task_id": "image-second"})
        second = self.model.submit(request)
        self.assertNotEqual(first.metadata["checkpoint"], second.metadata["checkpoint"])

    def test_upscaling_preserves_legacy_accepted_task_receipt(self):
        Image.new("RGB", (320, 180), "red").save(self.image)
        request = self.request("i2v")
        original_payload = self.model._payload(request, resize_image=False)
        self.model._http.opener.open.return_value = response({"task_id": "legacy-task"})
        with patch.object(self.model, "_payload", return_value=original_payload):
            accepted = self.model.submit(request)
        self.model._http.opener.open.reset_mock()
        restored = self.model.submit(request)
        self.assertEqual(restored.id, accepted.id)
        self.assertEqual(restored.metadata["checkpoint"], accepted.metadata["checkpoint"])
        self.model._http.opener.open.assert_not_called()

    def test_upscaling_does_not_retry_legacy_ambiguous_submission(self):
        Image.new("RGB", (320, 180), "red").save(self.image)
        request = self.request("i2v")
        original_payload = self.model._payload(request, resize_image=False)
        self.model._http.opener.open.side_effect = TimeoutError("Lost POST response")
        with patch.object(self.model, "_payload", return_value=original_payload):
            with self.assertRaises(RuntimeError):
                self.model.submit(request)
        self.model._http.opener.open.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "Submission outcome unknown"):
            self.model.submit(request)
        self.model._http.opener.open.assert_not_called()

    def test_no_cache_uses_new_run_directory(self):
        self.operation()
        self.context.reuse_results = False
        self.model.start(self.context)
        self.model._http.opener = Mock()
        operation = self.operation()
        self.assertTrue(
            Path(operation.metadata["checkpoint"]).is_relative_to(
                self.context.run_dir.resolve()
            )
        )
        self.model._http.opener.open.assert_called_once()

    def test_post_timeout_is_not_retried_or_resubmitted(self):
        self.model._http.opener.open.side_effect = URLError("timeout file-secret")
        with self.assertRaises(RuntimeError) as caught:
            self.model.submit(self.request())
        self.assertNotIn("file-secret", str(caught.exception))
        self.model._http.opener.open.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()

    def test_opted_in_timeout_reports_elapsed_and_preserves_unknown_receipt(self):
        self.model.options.update(continue_on_submission_timeout=True, request_timeout_seconds=600)
        self.model._http.opener.open.side_effect = URLError(TimeoutError("timed out file-secret"))
        with patch("worldaakit.models.seedance2p5.time.monotonic", side_effect=[0, 0, 10, 610]):
            with self.assertRaises(GenerationPending) as caught:
                self.model.submit(self.request())
        message = str(caught.exception)
        self.assertIn("timeout=600s, elapsed=600.0s, phase=open", message)
        self.assertNotIn("file-secret", message)
        self.model._http.opener.open.assert_called_once()
        self.assertEqual(self.model._http.opener.open.call_args.kwargs["timeout"], 600)
        (receipt,) = self.root.rglob("operation.json")
        self.assertTrue(read_json(receipt)["submission_pending"])
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()

    def test_timeout_while_reading_response_body_is_pending(self):
        self.model.options["continue_on_submission_timeout"] = True
        reply = response({})
        with patch.object(reply, "read", side_effect=TimeoutError("read timed out")):
            self.model._http.opener.open.return_value = reply
            with self.assertRaisesRegex(GenerationPending, "phase=read_body"):
                self.model.submit(self.request())
        self.assertEqual(len(list(self.root.rglob("operation.json"))), 1)

    def test_timeout_continuation_requires_typed_post_timeout(self):
        self.model.options["continue_on_submission_timeout"] = True
        self.model.options["max_retries"] = 0
        for method, exception in (
            ("POST", URLError("timeout")),
            ("POST", ConnectionResetError("timeout")),
            ("GET", TimeoutError("timeout")),
        ):
            with self.subTest(method=method, exception=exception):
                self.model._http.opener.open.side_effect = exception
                with self.assertRaises(RuntimeError) as caught:
                    self.model._json(method, "/video/generations")
                self.assertNotIsInstance(caught.exception, GenerationPending)
        with self.assertRaisesRegex(ValueError, "continue_on_submission_timeout"):
            Seedance2p5({"continue_on_submission_timeout": "false"})

    def test_timeout_exclusion_requires_explicit_option_and_definite_timeout(self):
        options = {"skip_timeouts": True}
        self.assertIsNone(Seedance2p5.classify(TimeoutError("timed out")))
        for failure in (TimeoutError("slow read"), URLError(TimeoutError("slow read"))):
            with self.subTest(failure=type(failure).__name__):
                self.assertEqual(Seedance2p5.classify(failure, options=options), Excluded("timeout", str(failure), permanent=False))
        # Runtime errors raised from None still retain their typed exception context.
        try:
            try:
                raise TimeoutError("The read operation timed out")
            except TimeoutError:
                raise RuntimeError("Seedance download failed: timed out") from None
        except RuntimeError as failure:
            self.assertEqual(Seedance2p5.classify(failure, options=options), Excluded("timeout", str(failure), permanent=False))
        for message in (
            "Seedance POST transport error: The read operation timed out",
            "Seedance GET transport error: timed out; timeout=600s, elapsed=600.0s, phase=open",
            "Seedance download failed: <urlopen error timed out>",
            "Seedance task task_abc-123 timed out; rerun to resume polling",
            "Seedance POST HTTP 504: gateway timeout",
        ):
            with self.subTest(message=message):
                self.assertEqual(Seedance2p5.classify(message, options=options), Excluded("timeout", message, permanent=False))
        for failure in (
            ConnectionResetError("timed out"), URLError("timed out"),
            RuntimeError("timed out"), "New submissions stopped after an error or cancellation",
            "Seedance POST transport error: Connection reset; timeout=600s, elapsed=600s, phase=open",
            "Seedance task task-0 failed: timeout mentioned in user content",
            "Seedance POST HTTP 401: timed out", "Submission outcome unknown;",
        ):
            with self.subTest(failure=str(failure)):
                self.assertIsNone(Seedance2p5.classify(failure, options=options))
        with self.assertRaisesRegex(ValueError, "skip_timeouts"):
            Seedance2p5({"skip_timeouts": "true"})

    def test_repeated_post_timeouts_keep_new_submissions_open(self):
        self.model.options["continue_on_submission_timeout"] = True
        self.model._http.opener.open.side_effect = TimeoutError("read timed out")
        for index in range(5):
            with self.assertRaises(GenerationPending):
                self.model.submit(self.request(case=str(index)))
        self.model._http.opener.open.side_effect = None
        self.assertEqual(self.operation(case="accepted").id, "task-test")
        self.assertEqual(self.model._http.opener.open.call_count, 6)
        receipts = [read_json(path) for path in self.root.rglob("operation.json")]
        self.assertEqual(sum(bool(item.get("submission_pending")) for item in receipts), 5)

    def test_unknown_submission_retried_on_next_run_with_backup(self):
        self.model.options["retry_unknown_submissions"] = True
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        with self.assertRaises(RuntimeError):
            self.model.submit(self.request())
        (checkpoint,) = self.root.rglob("operation.json")
        original = checkpoint.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()
        self.context.run_dir = self.root / "next-run"
        self.model._http.opener.open.side_effect = None
        operation = self.operation()
        backup = Path(operation.metadata["previous_unknown_receipt"])
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(read_json(checkpoint)["operation"]["id"], "task-test")
        self.assertEqual(self.model.submit(self.request()).id, operation.id)
        self.assertEqual(self.model._http.opener.open.call_count, 2)

    def test_retry_timeout_does_not_loop_in_same_run(self):
        self.model.options["retry_unknown_submissions"] = True
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        for name in ("first-run", "next-run"):
            self.context.run_dir = self.root / name
            with self.assertRaisesRegex(RuntimeError, "transport error"):
                self.model.submit(self.request())
            with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
                self.model.submit(self.request())
        self.assertEqual(self.model._http.opener.open.call_count, 2)
        self.assertEqual(len(list(self.root.rglob("operation.unknown-*.json"))), 1)

    def test_retry_preserves_unknown_receipt_when_budget_or_gate_stops_it(self):
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        with self.assertRaises(RuntimeError):
            self.model.submit(self.request())
        (checkpoint,) = self.root.rglob("operation.json")
        original = read_json(checkpoint)
        self.model.options["retry_unknown_submissions"] = True
        self.context.run_dir = self.root / "next-run"
        self.model.submission_policy = SubmissionPolicy(0, 0)
        with self.assertRaises(SubmissionStopped):
            self.model.submit(self.request())
        self.assertEqual(read_json(checkpoint), original)
        self.assertEqual(list(self.root.rglob("operation.unknown-*.json")), [])
        self.model.submission_policy = SubmissionPolicy(0)
        with patch.object(
            self.model.submission_policy, "before_post", side_effect=SubmissionStopped("stopped")
        ), self.assertRaises(SubmissionStopped):
            self.model.submit(self.request())
        self.assertEqual(read_json(checkpoint), original)
        self.model._http.opener.open.assert_called_once()

    def test_live_submission_lock_prevents_resubmission(self):
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        with self.assertRaises(RuntimeError):
            self.model.submit(self.request())
        (checkpoint,) = self.root.rglob("operation.json")
        self.model.options["retry_unknown_submissions"] = True
        self.context.run_dir = self.root / "next-run"
        with checkpoint.with_name("submission.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "Another submission owns"):
                self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()
        self.assertEqual(list(self.root.rglob("operation.unknown-*.json")), [])

    def test_legacy_unknown_receipt_retries_resized_image(self):
        Image.new("RGB", (320, 180), "red").save(self.image)
        request = self.request("i2v")
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        with patch.object(self.model, "_payload", return_value=self.model._payload(request, resize_image=False)):
            with self.assertRaises(RuntimeError):
                self.model.submit(request)
        (checkpoint,) = self.root.rglob("operation.json")
        original = {"submission_pending": True, "request_id": request.id}
        write_json(checkpoint, original)
        self.model.options["retry_unknown_submissions"] = True
        self.model._http.opener.open.side_effect = None
        self.model._http.opener.open.return_value = response({"task_id": "resized-task"})
        operation = self.model.submit(request)
        self.assertEqual(Path(operation.metadata["checkpoint"]), checkpoint.resolve())
        self.assertEqual(operation.metadata["reference_image"]["submitted_size"], [640, 360])
        self.assertEqual(read_json(operation.metadata["previous_unknown_receipt"]), original)
        self.assertEqual(len(list(self.root.rglob("operation.json"))), 1)
        self.assertEqual(self.model._http.opener.open.call_count, 2)

    def test_unknown_retry_requires_matching_intent_and_boolean_option(self):
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            Seedance2p5({"retry_unknown_submissions": "false"})
        self.model._http.opener.open.side_effect = TimeoutError("Lost response")
        with self.assertRaises(RuntimeError):
            self.model.submit(self.request())
        (checkpoint,) = self.root.rglob("operation.json")
        self.model.options["retry_unknown_submissions"] = True
        self.context.run_dir = self.root / "next-run"
        for record in ({}, {"submission_pending": True, "request_id": "other-request"}):
            write_json(checkpoint, record)
            with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
                self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()

    def test_response_without_task_id_can_be_retried_on_next_run(self):
        self.model.options["retry_unknown_submissions"] = True
        self.model._http.opener.open.return_value = response({"status": "QUEUED"})
        with self.assertRaisesRegex(RuntimeError, "returned no task ID"):
            self.model.submit(self.request())
        self.context.run_dir = self.root / "next-run"
        self.assertEqual(self.operation().id, "task-test")
        self.assertEqual(self.model._http.opener.open.call_count, 2)
        self.assertEqual(len(list(self.root.rglob("operation.unknown-*.json"))), 1)

    def test_rejected_submission_can_be_corrected_without_an_ambiguous_receipt(self):
        self.model._http.opener.open.side_effect = HTTPError(
            "https://api.example", 400, "invalid", {}, io.BytesIO(b"invalid parameter")
        )
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            self.model.submit(self.request())
        self.assertEqual(list(self.root.rglob("operation.json")), [])
        self.model._http.opener.open.side_effect = None
        self.assertEqual(self.operation().id, "task-test")
