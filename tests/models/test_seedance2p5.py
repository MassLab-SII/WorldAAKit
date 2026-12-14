from __future__ import annotations

import base64
import fcntl
import io
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image

from worldaakit.cli import load_env
from worldaakit.context import state_dir
from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.vbench2 import VBench2
from worldaakit.benchmarks.worldmodelbench import (
    WorldModelBenchI2V,
    WorldModelBenchT2V,
)
from worldaakit.contracts import Artifact, Request
from worldaakit.adapter import BenchmarkAdapter, Deferred, Excluded
from worldaakit.io import read_json, write_json
from worldaakit.models.seedance2p5 import BASE_URL, DEFAULTS, MODEL_ID, Seedance2p5, inspect_video
from worldaakit._engine.planner import bind
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import load_suite
from worldaakit.api.driver import GenerationPending, GenerationRejected, SubmissionPolicy, SubmissionStopped


GATEWAY = "https://gateway.example/v1"


def response(value):
    return io.BytesIO(json.dumps(value).encode())


def gateway_overload(code="system_memory_overloaded"):
    return HTTPError("https://api.example", 503, "overloaded", {}, response({
        "error": {"type": "new_api_error", "code": code, "message": "system overloaded"},
    }))


class Seedance2p5Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "frame.png"
        Image.new("RGB", (640, 360), "red").save(self.image)
        self.env = self.root / ".env"
        self.env.write_text("SEEDANCE_API_KEY=file-secret\n")
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.context = SimpleNamespace(
            run_dir=self.root / "run",
            reuse_results=True,
            report_progress=Mock(),
            log=Mock(),
            state_dir=lambda name: state_dir(self.root / ".state", name),
        )
        load_env(self.env)
        # Most cases exercise the gateway protocol; started() alone uses the official API.
        self.model = self.started({"base_url": GATEWAY})

    def started(self, options=None):
        model = Seedance2p5({"max_retries": 1, "submit_interval_seconds": 0, **(options or {})})
        model.start(self.context)
        model._http.opener = Mock()
        self.addCleanup(model.close)
        return model

    def request(self, endpoint="t2v", *, case="cat", **parameters):
        inputs = {"prompt": Artifact("core.text", data="A cat turns its head.")}
        if endpoint == "i2v":
            inputs["image"] = Artifact.file("core.image", self.image)
        return Request(
            id=f"req-{case}",
            case_id=case,
            endpoint=endpoint,
            inputs=inputs,
            outputs=("video",),
            parameters=parameters,
        )

    def operation(self, *, case="cat", **parameters):
        self.model._http.opener.open.return_value = response(
            {"task_id": "task-test", "status": "queued"}
        )
        return self.model.submit(self.request(case=case, **parameters))

    def completed(self, operation, *, nested=True):
        task = {
            "task_id": operation.id,
            "status": "SUCCESS",
            "data": {
                "model": MODEL_ID,
                "duration": 10,
                "resolution": "720p",
                "ratio": "16:9",
                "generate_audio": True,
                "content": {"video_url": "https://media.example/video.mp4"},
                "usage": {"completion_tokens": 100},
            },
        }
        self.model._http.opener.open.return_value = response(
            {"data": task} if nested else task
        )
        return self.model.poll(operation)

    def test_discovery_and_all_four_benchmark_bindings(self):
        self.assertIs(Registry.discover(strict=True).model("seedance2.5"), Seedance2p5)
        for benchmark, endpoint in (
            (WorldModelBenchT2V, "t2v"),
            (WorldModelBenchI2V, "i2v"),
            (PhyGround, "i2v"),
            (VBench2, "t2v"),
        ):
            self.assertEqual(
                bind(Seedance2p5.spec(), benchmark.spec()).endpoint, endpoint
            )

    def test_defaults_replace_foreign_diffusion_and_benchmark_seeds(self):
        for name in ("t2v", "i2v"):
            resolved = (
                Seedance2p5.spec()
                .endpoint(name)
                .resolve_parameters(
                    {
                        "frames": 49,
                        "fps": 8,
                        "steps": 50,
                        "guidance": 6,
                        "width": 720,
                        "height": 480,
                        "seed": 42,
                    }
                )
            )
            self.assertEqual(resolved, DEFAULTS)
        for parameters in (
            {"steps": 50},
            {"duration": 3},
            {"duration": -1},
            {"seed": -2},
            {"ratio": "16:9"},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                Seedance2p5.spec().endpoint("i2v").resolve_parameters(
                    overrides=parameters
                )

    def test_dotenv_loads_secret_without_serializing_it_and_shell_wins(self):
        self.assertEqual(self.model._http.secret, "file-secret")
        self.assertNotIn("file-secret", json.dumps(self.model.options))
        os.environ["SEEDANCE_API_KEY"] = "shell-secret"
        load_env(self.env)
        self.model.start(self.context)
        self.assertEqual(self.model._http.secret, "shell-secret")
        self.assertEqual(
            self.model.requirements_for_run()[f"assets-{self.model.id}"]["secrets"],
            ["SEEDANCE_API_KEY"],
        )
        self.model.close()
        self.assertIsNone(self.model._http)

    def test_i2v_encodes_local_first_frame_and_preserves_native_defaults(self):
        body = self.model.payload(self.request("i2v"))
        self.assertEqual(body["model"], MODEL_ID)
        self.assertNotIn("duration", body)
        self.assertEqual(
            body["metadata"],
            {k: v for k, v in DEFAULTS.items() if k not in ("seed", "duration")},
        )
        self.assertEqual(
            base64.b64decode(body["images"][0].split(",", 1)[1]), self.image.read_bytes()
        )
        self.assertNotIn("images", self.model.payload(self.request()))

    def test_http_submission_body_and_authentication(self):
        operation = self.operation(duration=5)
        req = self.model._http.opener.open.call_args.args[0]
        self.assertEqual(req.full_url, GATEWAY + "/video/generations")
        self.assertEqual(req.get_header("Authorization"), "Bearer file-secret")
        body = json.loads(req.data)
        self.assertEqual(body["duration"], 5)
        self.assertEqual(body["metadata"]["duration"], body["duration"])
        self.assertNotIn(
            "file-secret", Path(operation.metadata["checkpoint"]).read_text()
        )

    def test_base_url_defaults_to_official_ark_then_env_then_option(self):
        self.assertEqual(Seedance2p5().options["base_url"], BASE_URL)
        example = (Path(__file__).parents[2] / ".env.example").read_text()
        self.assertIn(f"SEEDANCE_BASE_URL={BASE_URL}\n", example)
        os.environ["SEEDANCE_BASE_URL"] = GATEWAY
        self.assertEqual(Seedance2p5().options["base_url"], GATEWAY)
        self.assertEqual(Seedance2p5({"base_url": BASE_URL}).options["base_url"], BASE_URL)

    def test_official_ark_task_api_submits_polls_and_collects(self):
        model = self.started()
        model._http.opener.open.return_value = response({"id": "cgt-test"})
        operation = model.submit(self.request("i2v", duration=5))
        req = model._http.opener.open.call_args.args[0]
        self.assertEqual(req.full_url, BASE_URL + "/contents/generations/tasks")
        self.assertEqual(req.get_header("Authorization"), "Bearer file-secret")
        body = json.loads(req.data)
        text, image = body.pop("content")
        self.assertEqual(text, {"type": "text", "text": "A cat turns its head."})
        self.assertEqual(image["role"], "first_frame")
        self.assertEqual(
            base64.b64decode(image["image_url"]["url"].split(",", 1)[1]),
            self.image.read_bytes(),
        )
        forwarded = {**{k: v for k, v in DEFAULTS.items() if k != "seed"}, "duration": 5}
        self.assertEqual(body, {"model": MODEL_ID, **forwarded})
        self.assertEqual(operation.id, "cgt-test")
        self.assertEqual(operation.metadata["forwarded_parameters"], forwarded)

        model._http.opener.open.return_value = response({
            "id": "cgt-test",
            "model": MODEL_ID,
            "status": "succeeded",
            "duration": 5,
            "ratio": "16:9",
            "content": {"video_url": "https://media.example/video.mp4"},
            "usage": {"completion_tokens": 100},
        })
        completed = model.poll(operation)
        req = model._http.opener.open.call_args.args[0]
        self.assertEqual(req.full_url, BASE_URL + "/contents/generations/tasks/cgt-test")
        self.assertEqual(completed.state, "completed")
        with patch.object(model, "_download", return_value={"duration_seconds": 5.04}) as download:
            bundle = model.collect(completed)
        self.assertEqual(download.call_args.args[0], "https://media.example/video.mp4")
        self.assertEqual(bundle.provenance["base_url"], BASE_URL)
        self.assertEqual(bundle.provenance["reported_parameters"]["ratio"], "16:9")
        self.assertEqual(bundle.usage["completion_tokens"], 100)

    def test_an_expired_video_url_is_refreshed_from_the_accepted_task(self):
        model = self.started()
        model._http.opener.open.return_value = response({"id": "cgt-test"})
        operation = model.submit(self.request("i2v", duration=5))
        done = {"id": "cgt-test", "model": MODEL_ID, "status": "succeeded",
                "content": {"video_url": "https://media.example/expired.mp4"}}
        model._http.opener.open.return_value = response(done)
        completed = model.poll(operation)
        refreshed = {**done, "content": {"video_url": "https://media.example/fresh.mp4"}}
        model._http.opener.open.reset_mock()
        model._http.opener.open.return_value = response(refreshed)
        downloads = [RuntimeError("Seedance download failed: HTTP 403"), {"duration_seconds": 5.04}]
        with patch.object(model, "_download", side_effect=downloads) as download:
            model.collect(completed)
        self.assertEqual([call.args[0] for call in download.call_args_list],
                         ["https://media.example/expired.mp4", "https://media.example/fresh.mp4"])
        # One GET of the accepted task; nothing is submitted again.
        (call,) = model._http.opener.open.call_args_list
        self.assertEqual((call.args[0].get_method(), call.args[0].full_url),
                         ("GET", BASE_URL + "/contents/generations/tasks/cgt-test"))
        saved = read_json(Path(completed.metadata["checkpoint"]))["operation"]["metadata"]["task"]
        self.assertEqual(saved["content"]["video_url"], "https://media.example/fresh.mp4")

    def test_official_ark_failed_task_is_terminal_not_an_api_error(self):
        model = self.started()
        model._http.opener.open.return_value = response({"id": "cgt-test"})
        operation = model.submit(self.request())
        model._http.opener.open.return_value = response({"id": "cgt-other", "status": "running"})
        with self.assertRaisesRegex(RuntimeError, "different task ID"):
            model.poll(operation)
        model._http.opener.open.return_value = response({
            "id": "cgt-test",
            "status": "failed",
            "error": {"code": "OutputVideoSensitiveContentDetected", "message": "rejected"},
        })
        failed = model.poll(operation)
        self.assertEqual(failed.state, "failed")
        with self.assertRaises(GenerationRejected) as caught:
            model.collect(failed)
        self.assertEqual(caught.exception.code, "OutputVideoSensitiveContentDetected")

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

    def test_small_reference_is_upscaled_without_mutating_source_or_output_settings(self):
        Image.new("RGB", (320, 180), "red").save(self.image)
        original = self.image.read_bytes()
        request = self.request("i2v")
        body = self.model.payload(request)
        with Image.open(io.BytesIO(base64.b64decode(body["images"][0].split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (640, 360))
            self.assertGreaterEqual(min(image.size), 300)
            self.assertGreaterEqual(image.width * image.height, 90000)
            self.assertEqual(image.width * 180, image.height * 320)
        self.assertEqual(self.image.read_bytes(), original)
        self.assertEqual(body["metadata"]["resolution"], "720p")
        self.model._http.opener.open.return_value = response({"task_id": "resized-task"})
        operation = self.model.submit(request)
        self.assertEqual(operation.metadata["reference_image"], {
            "original_size": [320, 180], "submitted_size": [640, 360], "resampling": "lanczos",
        })

    def test_small_data_url_is_upscaled_and_remote_url_is_preserved(self):
        Image.new("RGB", (180, 320), "red").save(self.image)
        artifact = Artifact("core.image", data="data:image/png;base64," + base64.b64encode(self.image.read_bytes()).decode())
        url, metadata = Seedance2p5._image_url(artifact)
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (360, 640))
        self.assertEqual(metadata["original_size"], [180, 320])
        remote = Artifact("core.image", uri="https://example.com/frame.png")
        self.assertEqual(Seedance2p5._image_url(remote), (remote.uri, {}))

    def test_invalid_reference_is_rejected_before_submission(self):
        self.image.write_bytes(b"invalid image")
        with self.assertRaises(OSError):
            self.model.submit(self.request("i2v"))
        self.model._http.opener.open.assert_not_called()
        self.assertEqual(list(self.root.rglob("operation.json")), [])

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

    def test_public_examples_can_use_seedance_native_defaults(self):
        examples = Path(__file__).parents[2] / "examples"
        runs = []
        for filename in ("worldmodelbench/worldmodelbench_wan2.2-5b.yaml", "phyground/phyground_wan2.2-5b.yaml", "vbench2/vbench2_wan2.2-5b.yaml"):
            for run in load_suite(examples / filename).runs:
                runs.append({
                    "model": Seedance2p5.id,
                    "endpoint": run.model.endpoint,
                    "model_options": {},
                    "parameters": {},
                    "benchmark": run.benchmark.id,
                    "benchmark_options": dict(run.benchmark.options),
                })
        config = self.root / "seedance-suite.json"
        write_json(config, {"runs": runs})
        suite = load_suite(config)
        self.assertEqual(
            [run.benchmark.id for run in suite.runs],
            ["worldmodelbench-t2v", "worldmodelbench-i2v", "phyground", "vbench2"],
        )
        registry = Registry.discover(strict=True)
        for run in suite.runs:
            self.assertEqual(run.model.parameters, {})
            endpoint = bind(
                Seedance2p5.spec(), registry.benchmark(run.benchmark.id).spec(),
                endpoint=run.model.endpoint,
            ).endpoint
            self.assertEqual(
                Seedance2p5.spec().endpoint(endpoint).resolve_parameters(), DEFAULTS
            )
            self.assertNotIn("limit", run.benchmark.options)
        self.assertFalse(suite.test_mode)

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


if __name__ == "__main__":
    unittest.main()
