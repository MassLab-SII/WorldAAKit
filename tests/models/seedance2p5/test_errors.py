from __future__ import annotations

import io
import json
from unittest.mock import patch
from urllib.error import HTTPError

from worldaakit.adapter import Deferred
from worldaakit.api.driver import GenerationPending, GenerationRejected
from worldaakit.io import read_json
from worldaakit.models.seedance2p5 import Seedance2p5

from .support import SeedanceCase, gateway_overload, response


class ProviderErrorTest(SeedanceCase):
    def test_structured_privacy_rejection_is_per_case_and_redacted(self):
        upstream = {
            "error": {
                "code": "InputImageSensitiveContentDetected.PrivacyInformation",
                "message": "Input may contain a real person; file-secret",
            }
        }
        detail = {"code": "fail_to_fetch_task", "message": json.dumps(upstream)}
        self.model._http.opener.open.side_effect = HTTPError(
            "https://api.example", 400, "rejected", {}, response(detail)
        )
        with self.assertRaises(GenerationRejected) as caught:
            self.model.submit(self.request("i2v"))
        self.assertEqual(caught.exception.code, upstream["error"]["code"])
        self.assertNotIn("file-secret", str(caught.exception))
        self.model._http.opener.open.assert_called_once()
        self.assertEqual(list(self.root.rglob("operation.json")), [])

    def test_privacy_text_or_other_http_status_does_not_relax_circuit_breaker(self):
        self.model.options["max_retries"] = 0
        details = (
            (400, {"code": "invalid_parameter", "message": "privacy / real person"}),
            (400, {"message": "InputImageSensitiveContentDetected.PrivacyInformation"}),
            (400, {"message": "The request failed because the output video may be related to copyright restrictions. Request id: request-1"}),
            (401, {"code": "InputImageSensitiveContentDetected.PrivacyInformation"}),
            (429, {"code": "InputImageSensitiveContentDetected.PrivacyInformation"}),
            (500, {"code": "InputImageSensitiveContentDetected.PrivacyInformation"}),
        )
        for index, (status, detail) in enumerate(details):
            with self.subTest(status=status, detail=detail):
                self.model._http.opener.open.side_effect = HTTPError(
                    "https://api.example", status, "failed", {}, response(detail)
                )
                with self.assertRaises(RuntimeError) as caught:
                    self.model.submit(self.request(case=str(index)))
                self.assertNotIsInstance(caught.exception, GenerationRejected)

    def test_application_error_with_privacy_code_is_per_case(self):
        self.model._http.opener.open.return_value = response(
            {"error": {"code": "InputImageSensitiveContentDetected.PrivacyInformation"}}
        )
        with self.assertRaises(GenerationRejected):
            self.model.submit(self.request())
        self.model._http.opener.open.assert_called_once()
        self.assertEqual(list(self.root.rglob("operation.json")), [])

    def test_terminal_content_rejection_preserves_accepted_task_receipt(self):
        for code in (
            "InputImageSensitiveContentDetected.PrivacyInformation",
            "OutputVideoSensitiveContentDetected",
            "OutputAudioSensitiveContentDetected.PolicyViolation",
        ):
            with self.subTest(code=code):
                operation = self.operation(case=code)
                self.model._http.opener.open.return_value = response(
                    {"status": "FAILED", "fail_reason": {"code": code}}
                )
                failed = self.model.poll(operation)
                with self.assertRaises(GenerationRejected) as caught:
                    self.model.collect(failed)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(
                    read_json(operation.metadata["checkpoint"])["operation"]["id"],
                    operation.id,
                )

    def test_terminal_plaintext_moderation_maps_exact_provider_messages(self):
        messages = (
            ("output video", "be related to copyright restrictions", "OutputVideoSensitiveContentDetected.PolicyViolation"),
            ("output video", "contain sensitive information", "OutputVideoSensitiveContentDetected"),
            ("output audio", "be related to copyright restrictions", "OutputAudioSensitiveContentDetected.PolicyViolation"),
            ("input image", "contain real person", "InputImageSensitiveContentDetected.PrivacyInformation"),
        )
        for index, (kind, reason, code) in enumerate(messages):
            with self.subTest(code=code):
                message = f"The request failed because the {kind} may {reason}\n. Request id: request-{index}."
                operation = self.operation(case=f"plaintext-{index}")
                self.model._http.opener.open.return_value = response(
                    {"status": "FAILED", "fail_reason": message}
                )
                failed = self.model.poll(operation)
                with self.assertRaises(GenerationRejected) as caught:
                    self.model.collect(failed)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(
                    Seedance2p5.classify(
                        f"Seedance task {operation.id} failed: {message}"
                    ).code,
                    code,
                )
                self.assertEqual(
                    read_json(operation.metadata["checkpoint"])["operation"]["id"],
                    operation.id,
                )

    def test_terminal_unknown_messages_are_not_content_rejections(self):
        messages = (
            "copyright restrictions",
            "The request failed because the output video may be related to copyright restrictions.",
            "Temporary service failure. Request id: request-1",
            "Prompt mentioned OutputVideoSensitiveContentDetected.PolicyViolation",
            "Quoted: The request failed because the output video may be related to copyright restrictions. Request id: request-1",
        )
        for index, message in enumerate(messages):
            with self.subTest(message=message):
                operation = self.operation(case=f"unknown-{index}")
                self.model._http.opener.open.return_value = response(
                    {"status": "FAILED", "fail_reason": message}
                )
                with self.assertRaises(RuntimeError) as caught:
                    self.model.collect(self.model.poll(operation))
                self.assertNotIsInstance(caught.exception, GenerationRejected)
                self.assertIsNone(Seedance2p5.classify(
                    f"Seedance task {operation.id} failed: {message}"
                ))

    def test_get_retries_transient_errors_with_documented_interval(self):
        operation = self.operation()
        self.model._http.opener.open.side_effect = [
            HTTPError("https://api.example", 503, "busy", {}, io.BytesIO(b"busy")),
            response({"status": "running"}),
        ]
        with patch("worldaakit.models.seedance2p5.time.sleep") as sleep:
            self.assertEqual(self.model.poll(operation).state, "running")
            sleep.assert_called_once_with(30)

    def test_gateway_not_start_is_a_pending_task(self):
        operation = self.operation()
        self.model._http.opener.open.return_value = response(
            {
                "code": "success",
                "data": {"task_id": operation.id, "status": "NOT_START"},
            }
        )
        queued = self.model.poll(operation)
        self.assertEqual(queued.state, "running")
        self.assertEqual(
            read_json(queued.metadata["checkpoint"])["operation"]["id"], operation.id
        )

    def test_post_429_retries_but_post_500_is_ambiguous(self):
        self.model._http.opener.open.side_effect = [
            HTTPError("https://api.example", 429, "busy", {}, io.BytesIO(b"busy")),
            response({"task_id": "task-later", "status": "queued"}),
        ]
        with patch("worldaakit.models.seedance2p5.time.sleep"):
            self.assertEqual(self.model.submit(self.request()).id, "task-later")
        self.model._http.opener.open.side_effect = HTTPError(
            "https://api.example", 500, "busy", {}, io.BytesIO(b"file-secret")
        )
        with self.assertRaisesRegex(RuntimeError, "HTTP 500") as caught:
            self.model.submit(self.request(case="second"))
        self.assertNotIn("file-secret", str(caught.exception))

    def test_gateway_overload_retries_before_creating_one_task(self):
        for code in ("system_memory_overloaded", "system_cpu_overloaded", "system_disk_overloaded"):
            with self.subTest(code=code):
                self.model._http.opener.open.reset_mock()
                self.model._http.opener.open.side_effect = [
                    gateway_overload(code), response({"task_id": f"task-{code}"}),
                ]
                with patch.object(self.model.submission_policy, "delay") as delay:
                    operation = self.model.submit(self.request(case=code))
                self.assertEqual(operation.id, f"task-{code}")
                self.assertEqual(self.model._http.opener.open.call_count, 2)
                self.assertIn(((30.0,), {}), delay.call_args_list)
                saved = read_json(operation.metadata["checkpoint"])
                self.assertEqual(saved["operation"]["id"], operation.id)

    def test_exhausted_overload_leaves_no_unknown_receipt_and_can_resume(self):
        self.model._http.opener.open.side_effect = [gateway_overload(), gateway_overload()]
        with patch.object(self.model.submission_policy, "delay"):
            with self.assertRaisesRegex(GenerationPending, "retries exhausted") as caught:
                self.model.submit(self.request())
        self.assertEqual(self.model._http.opener.open.call_count, 2)
        self.assertFalse(list(self.model._root.rglob("operation.json")))
        self.assertIsInstance(self.model.classify(caught.exception, options={"skip_timeouts": True}), Deferred)
        self.context.run_dir = self.root / "resumed"
        self.model._http.opener.open.side_effect = None
        self.assertEqual(self.operation().id, "task-test")
        self.assertFalse(list(self.model._root.rglob("operation.unknown-*.json")))

    def test_poll_overload_preserves_accepted_task_without_resubmission(self):
        operation = self.operation()
        self.model._http.opener.open.reset_mock()
        self.model._http.opener.open.side_effect = [gateway_overload(), gateway_overload()]
        with patch.object(self.model.submission_policy, "delay"):
            with self.assertRaises(GenerationPending):
                self.model.poll(operation)
        self.assertEqual(read_json(operation.metadata["checkpoint"])["operation"]["id"], operation.id)
        self.model._http.opener.open.reset_mock()
        restored = self.model.submit(self.request())
        self.model._http.opener.open.assert_not_called()
        self.model._http.opener.open.side_effect = None
        self.assertEqual(self.completed(restored).state, "completed")

    def test_overload_followed_by_ambiguous_post_preserves_unknown_receipt(self):
        self.model._http.opener.open.side_effect = [
            gateway_overload(), HTTPError("https://api.example", 500, "failed", {}, response({})),
        ]
        with patch.object(self.model.submission_policy, "delay"):
            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                self.model.submit(self.request())
        (checkpoint,) = self.model._root.rglob("operation.json")
        self.assertTrue(read_json(checkpoint)["submission_pending"])
        with self.assertRaisesRegex(RuntimeError, "outcome unknown"):
            self.model.submit(self.request())
        self.assertEqual(self.model._http.opener.open.call_count, 2)

    def test_only_structured_pre_submission_overload_is_retryable(self):
        error = {"type": "new_api_error", "code": "system_memory_overloaded"}
        for index, (status, body) in enumerate([
            (503, {"error": {"message": "system_memory_overloaded"}}),
            (503, {"error": {"type": "upstream_error", "code": "system_memory_overloaded"}}),
            (503, {"error": {"type": "new_api_error", "code": ["system_memory_overloaded"]}}),
            (503, {"error": error, "task_id": "accepted"}),
            (503, {"error": error, "data": {"task_id": "accepted"}}),
            (403, {"error": error}),
        ]):
            with self.subTest(status=status, body=body):
                self.model._http.opener.open.reset_mock()
                self.model._http.opener.open.side_effect = HTTPError(
                    "https://api.example", status, "failed", {}, response(body),
                )
                with self.assertRaises(RuntimeError) as caught:
                    self.model.submit(self.request(case=f"invalid-{index}"))
                self.assertNotIsInstance(caught.exception, GenerationPending)
                self.assertEqual(self.model._http.opener.open.call_count, 1)
