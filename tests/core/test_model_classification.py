from __future__ import annotations

import json
import errno
import os
import unittest
from unittest.mock import patch

from worldaakit import Deferred, Excluded, ModelAdapter
from worldaakit.api.driver import (
    GenerationPending,
    GenerationRejected,
    SubmissionStopped,
    error_message,
)
from worldaakit.models.seedance2p5 import Seedance2p5


class ModelClassificationTest(unittest.TestCase):
    code = "OutputVideoSensitiveContentDetected.PolicyViolation"

    def test_base_requires_explicit_failure_policy(self):
        self.assertIsNone(ModelAdapter.classify(RuntimeError("failed")))
        self.assertEqual(ModelAdapter.classify(GenerationPending("later")), Deferred("later"))
        stopped = ModelAdapter.classify(SubmissionStopped("cancelled"))
        self.assertIsInstance(stopped, Deferred)
        self.assertTrue(stopped.stop)
        refusal = ModelAdapter.classify(GenerationRejected("refused", code="unknown"))
        self.assertTrue(refusal.permanent)
        self.assertFalse(refusal.allow_scoring)

    def test_single_entry_replaces_all_old_model_policy_hooks(self):
        for name in (
            "judge_rejection_codes", "judge_skip_codes", "redact_error",
            "content_rejection_code", "generation_skip_code", "generation_error_is_pending",
        ):
            self.assertFalse(hasattr(ModelAdapter, name), name)
            self.assertFalse(hasattr(Seedance2p5, name), name)

    def test_policy_precedence_is_independent_of_credentials_or_model_construction(self):
        options = {"retry_failed_samples": True, "skip_timeouts": True}
        with (
            patch.object(Seedance2p5, "__init__", side_effect=AssertionError("No model construction")),
            patch("worldaakit.api.http.api_key", side_effect=AssertionError("No credential I/O")),
            patch.dict(os.environ, {}, clear=True),
        ):
            refusal = Seedance2p5.classify(GenerationRejected("refused", code=self.code), options=options)
            self.assertEqual(refusal, Excluded(self.code, "refused"))
            self.assertTrue(Seedance2p5.classify(SubmissionStopped("budget reached"), options=options).stop)
            self.assertEqual(Seedance2p5.classify(TimeoutError("slow"), options=options), Deferred("slow"))
            self.assertEqual(
                Seedance2p5.classify(TimeoutError("slow"), options={"skip_timeouts": True}),
                Excluded("timeout", "slow", permanent=False),
            )
            self.assertIsNone(Seedance2p5.classify(TimeoutError("slow")))

    def test_recovery_does_not_turn_contract_errors_or_cancellation_into_retries(self):
        options = {"retry_failed_samples": True}
        for failure in (
            ValueError("configuration"), TypeError("input"), AssertionError("contract"),
            FileNotFoundError("missing input"), PermissionError("cannot persist receipt"),
            OSError(errno.ENOSPC, "disk full"), KeyboardInterrupt(),
        ):
            with self.subTest(error=type(failure).__name__):
                self.assertIsNone(Seedance2p5.classify(failure, options=options))
        for failure in (
            OSError("network"), RuntimeError("provider failure"),
            json.JSONDecodeError("invalid", "?", 0),
            ValueError("Seedance download contains no video stream"),
            ValueError("Seedance download has incomplete video frames"),
        ):
            with self.subTest(error=type(failure).__name__):
                self.assertIsInstance(Seedance2p5.classify(failure, options=options), Deferred)

    def test_unknown_provider_refusal_remains_unscorable_under_retry_policy(self):
        outcome = Seedance2p5.classify(
            GenerationRejected("unsupported refusal", code="invalid_parameter"),
            options={"retry_failed_samples": True},
        )
        self.assertTrue(outcome.permanent)
        self.assertFalse(outcome.allow_scoring)

    def test_historical_structured_refusal_does_not_match_quoted_prompt_words(self):
        error = "Seedance POST HTTP 400: " + json.dumps({"error": {"code": self.code}})
        self.assertEqual(Seedance2p5.classify(error), Excluded(self.code, error))
        for message in (
            "privacy and copyright",
            f"Seedance POST HTTP 400: {json.dumps({'message': self.code})}",
            f"Seedance POST HTTP 401: {json.dumps({'code': self.code})}",
        ):
            self.assertIsNone(Seedance2p5.classify(message))

    def test_fatal_and_recoverable_messages_use_the_same_driver_redaction(self):
        with patch.dict(os.environ, {"CUSTOM_KEY": "sensitive-value"}):
            for error in (ValueError("bad sensitive-value"), TimeoutError("slow sensitive-value")):
                self.assertNotIn("sensitive-value", error_message(error, {"api_key_env": "CUSTOM_KEY"}))

    def test_saved_refusal_cannot_override_current_scoring_policy(self):
        approved = Seedance2p5.classify(GenerationRejected("rejected", code=self.code))
        self.assertTrue(approved.allow_scoring)
        unknown = Seedance2p5.classify(GenerationRejected("rejected", code="invalid_parameter"))
        self.assertFalse(unknown.allow_scoring)

    def test_timeout_exclusion_reopens_when_the_policy_changes(self):
        self.assertEqual(
            Seedance2p5.classify(TimeoutError("slow read"), options={"skip_timeouts": True}),
            Excluded("timeout", "slow read", permanent=False),
        )
        for options in ({"retry_failed_samples": True, "skip_timeouts": True}, {"skip_timeouts": False}):
            with self.subTest(options=options):
                self.assertNotIsInstance(Seedance2p5.classify(TimeoutError("slow read"), options=options), Excluded)


if __name__ == "__main__":
    unittest.main()
