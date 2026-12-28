"""Split evaluation: ``--skip-score`` on one machine, ``--score-from`` on another."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from split_runs import SplitRunMixin

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.cli import load_env
from worldaakit.io import read_json, write_json
from worldaakit.models.seedance2p5 import Seedance2p5
from worldaakit.options import Option
from worldaakit.registry import Registry


class SplitFixture(BenchmarkAdapter):
    id = "split-fixture"
    protocol = "generation.image_text_to_video"
    inputs = {"prompt": "core.text", "image": "core.image"}
    outputs = {"video": "core.video"}
    options = {"data": Option(path=True)}
    scored = []

    def cases(self, context):
        data = Path(self.options["data"])
        rows = read_json(data / "rows.json")[: self.options.get("limit")]
        for index in rows:
            yield self.case(
                f"case-{index}",
                inputs={"prompt": f"prompt-{index}", "image": data / "image.png"},
                metadata={"record": {"index": index}},
            )

    def evaluate(self, cases, predictions, context):
        self.scored.append([case.id for case in cases])
        for case, prediction in zip(cases, predictions, strict=True):
            assert case.id == prediction.case_id
            assert Path(case.inputs["image"].uri).is_file()
            assert Path(prediction.outputs["video"].uri).is_file()
        return {"mean_index": sum(case.metadata["record"]["index"] for case in cases) / len(cases)}


class SeedanceSplitTest(SplitRunMixin, unittest.TestCase):
    """Paid-API safety across split runs: no duplicate POST, explicit exclusions, no key to score."""

    def setUp(self):
        import av
        from PIL import Image

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = self.root / ".env"
        self.env.write_text("SEEDANCE_API_KEY=fixture-secret\n")
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        load_env(self.env)
        self.data = self.root / "cpu-data"
        self.data.mkdir()
        Image.new("RGB", (640, 360), "red").save(self.data / "image.png")
        self.video = self.root / "video.mp4"
        with av.open(str(self.video), "w") as container:
            stream = container.add_stream("mpeg4", rate=24)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for _ in range(2):
                frame = av.VideoFrame(64, 48, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        self.registry = Registry()
        self.registry.register_benchmark(SplitFixture, source="fixture")
        SplitFixture.scored = []
        self.posts, self.gets, self.tasks = [], [], {}
        self.network_lock = threading.Lock()
        self.ambiguous_post = False
        self.fail_get = False
        self.timeout_prompts, self.rejected_prompts, self.failed_prompts = set(), set(), {}
        self.rejection_code = "InputImageSensitiveContentDetected.PrivacyInformation"
        self.post_failure = None
        owner = self

        class Transport:
            def open(self, request, timeout=None):
                if request.get_method() == "POST":
                    with owner.network_lock:
                        payload = json.loads(request.data)
                        owner.posts.append(payload)
                        if payload["prompt"] in owner.rejected_prompts:
                            body = {"code": "fail_to_fetch_task", "message": json.dumps({"error": {
                                "code": owner.rejection_code,
                                "message": "Input image may contain real person"}})}
                            raise HTTPError(request.full_url, 400, "input rejected", {},
                                            io.BytesIO(json.dumps(body).encode()))
                        if owner.post_failure:
                            raise HTTPError(request.full_url, owner.post_failure, "failed", {},
                                            io.BytesIO(b'{"code":"invalid_api_key"}'))
                        task_id = f"task-{len(owner.posts)}"
                        owner.tasks[task_id] = payload
                    if owner.ambiguous_post:
                        raise OSError("Connection lost after submission")
                    if payload["prompt"] in owner.timeout_prompts:
                        raise TimeoutError("The read operation timed out")
                    return io.BytesIO(json.dumps({"task_id": task_id, "status": "QUEUED"}).encode())
                if "video/generations/" in request.full_url:
                    task_id = request.full_url.rsplit("/", 1)[-1]
                    owner.gets.append(task_id)
                    if owner.fail_get:
                        raise OSError("Temporary polling outage")
                    prompt = owner.tasks[task_id]["prompt"]
                    task = {"task_id": task_id}
                    if prompt in owner.failed_prompts:
                        task.update(status="FAILED", fail_reason=owner.failed_prompts[prompt])
                    else:
                        task.update(status="SUCCESS", result_url="https://media.example/video.mp4")
                    return io.BytesIO(json.dumps(task).encode())
                return io.BytesIO(owner.video.read_bytes())

        class FakeSeedance(Seedance2p5):
            def start(self, context):
                super().start(context)
                self._http.opener = Transport()

        self.registry.register_model(FakeSeedance, source="fixture")
        self.count = 1
        self.model_options = {}

    def config(self, name, benchmark=SplitFixture, **runtime):
        write_json(self.data / "rows.json", list(range(self.count)))
        options = {
            # Transport fakes the gateway protocol, not the official Ark default.
            "base_url": "https://gateway.example/v1",
            "cache_dir": str(self.root / "api-cache"),
            "max_retries": 0, "poll_interval_seconds": 0.001, "submit_interval_seconds": 0,
            **self.model_options, **runtime,
        }
        return self.write_suite(name, [{"id": Seedance2p5.id, "options": options}],
                                [{"id": benchmark.id, "options": {"data": str(self.data)}}])

    def infer(self, **runtime):
        return self.run_suite(self.config("infer", **runtime), stop_after="predict")

    def judge(self, source=None, benchmark=SplitFixture):
        return self.run_suite(self.config("judge", benchmark), predictions_from=source or self.root / "infer")

    def remove_inference_machine(self):
        """Keep only the inference outputs, moved to another path."""
        moved = self.root / "gpu-server" / "infer"
        moved.parent.mkdir()
        shutil.move(str(self.root / "infer"), moved)
        shutil.rmtree(self.data)
        shutil.rmtree(self.root / "api-cache")
        self.env.unlink()
        os.environ.pop("SEEDANCE_API_KEY")
        return moved

    def enable(self, **policy):
        self.model_options.update(policy)

    def test_moved_predictions_score_without_key_dataset_receipts_or_api(self):
        self.assertTrue(self.infer()["success"])
        self.assertEqual(len(self.posts), 1)
        for path in (self.root / "infer").rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl"}:
                self.assertNotIn("fixture-secret", path.read_text(), path)
        moved = self.remove_inference_machine()
        with (
            patch.object(Seedance2p5, "__init__", side_effect=AssertionError("no API adapter")),
            patch.object(Seedance2p5, "start", side_effect=AssertionError("no API start")),
        ):
            first = self.judge(moved)
            again = self.judge(moved)
        self.assertTrue(first["success"], first)
        self.assertTrue(again["success"], again)
        self.assertEqual(first["cells"][0]["metrics"], {"mean_index": 0})
        self.assertEqual(again["cells"][0]["stages"]["evaluate"]["status"], "cached")
        self.assertEqual(SplitFixture.scored, [["case-0"]])
        self.assertEqual(len(self.posts), 1)

    def test_shared_budget_resumes_and_completed_videos_are_never_resubmitted(self):
        self.count = 5
        self.assertFalse(self.infer(concurrency=4, max_new_tasks=2)["success"])
        self.assertEqual(len(self.posts), 2)
        self.assertFalse(self.judge()["success"])
        self.assertTrue(self.infer(concurrency=3, max_new_tasks=3)["success"])
        self.assertEqual(len(self.posts), 5)
        repeated = self.infer(max_new_tasks=0)
        self.assertTrue(repeated["success"])
        self.assertEqual(repeated["cells"][0]["stages"]["predict"]["status"], "cached")
        self.assertEqual(len(self.posts), 5)

    def test_polling_failure_resumes_the_same_paid_task(self):
        self.fail_get = True
        self.assertFalse(self.infer()["success"])
        self.fail_get = False
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.gets, ["task-1", "task-1"])

    def test_ambiguous_submission_stops_new_paid_tasks(self):
        self.count = 3
        self.ambiguous_post = True
        self.assertFalse(self.infer()["success"])
        self.assertEqual(len(self.posts), 1)
        self.ambiguous_post = False
        again = self.infer()
        self.assertFalse(again["success"])
        self.assertEqual(len(self.posts), 1)
        errors = read_json(self.cell_runs(again)[0] / "evidence" / "inference-errors.json")
        self.assertIn("Submission outcome unknown", json.dumps(errors))

    def test_enabled_unknown_retry_resubmits_once_and_scores(self):
        self.count = 3
        self.ambiguous_post = True
        self.assertFalse(self.infer()["success"])
        self.ambiguous_post = False
        self.enable(retry_unknown_submissions=True)
        self.assertTrue(self.infer(concurrency=3)["success"])
        self.assertEqual(len(self.posts), 4)
        self.assertEqual(len(list((self.root / "api-cache").glob("*/operation.unknown-*.json"))), 1)
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 4)
        self.assertTrue(self.judge()["success"])
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-2"]])

    def test_sample_failures_continue_and_only_failed_samples_are_retried(self):
        self.count = 4
        self.enable(retry_failed_samples=True, retry_unknown_submissions=True)
        self.failed_prompts["prompt-0"] = "The service encountered an unexpected internal error."
        self.timeout_prompts.add("prompt-1")
        self.rejected_prompts.add("prompt-2")
        self.assertFalse(self.infer(concurrency=2)["success"])
        self.assertEqual(len(self.posts), 4)
        self.failed_prompts.clear()
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(sorted(post["prompt"] for post in self.posts[4:]), ["prompt-0", "prompt-1"])
        self.assertEqual(len(list((self.root / "api-cache").rglob("operation.failed-*.json"))), 1)
        self.assertEqual(len(list((self.root / "api-cache").rglob("operation.unknown-*.json"))), 1)
        gets = list(self.gets)
        self.assertTrue(self.infer()["success"])
        self.assertEqual((len(self.posts), self.gets), (6, gets))
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(self.coverage(scored)["rejected_cases"], 1)
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-3"]])

    def test_timeout_exclusions_score_the_rest_without_calling_the_api(self):
        self.count = 6
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.update({"prompt-0", "prompt-2"})
        self.rejected_prompts.add("prompt-1")
        report = self.infer(concurrency=3)
        self.assertTrue(report["success"], report)
        self.assertEqual(len(self.posts), 6)
        receipts = {path: path.read_bytes() for path in (self.root / "api-cache").rglob("operation.json")}
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(len(self.posts), 6)
        self.assertTrue(all(path.read_bytes() == data for path, data in receipts.items()))
        moved = self.remove_inference_machine()
        with patch.object(Seedance2p5, "__init__", side_effect=AssertionError("no API adapter")):
            scored = self.judge(moved)
        self.assertTrue(scored["success"], scored)
        self.assertEqual(SplitFixture.scored, [["case-3", "case-4", "case-5"]])
        coverage = self.coverage(scored)
        self.assertEqual((coverage["scored_cases"], coverage["skipped_cases"], coverage["rejected_cases"]),
                         (3, 2, 1))
        self.assertEqual(coverage["generation_coverage"], 0.5)
        self.assertIn("generation timed out", coverage["note"])
        self.assertIn("Moderation rejected", coverage["note"])
        self.assertEqual({item["case_id"] for item in coverage["excluded_samples"]
                          if item["category"] == "timeout"}, {"case-0", "case-2"})

    def test_retry_policy_reopens_timeout_exclusions(self):
        self.count = 4
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.update({"prompt-0", "prompt-1"})
        self.rejected_prompts.add("prompt-2")
        self.assertTrue(self.infer()["success"])
        # A new policy is a new prediction identity: old exclusions are not scored under it.
        self.enable(retry_failed_samples=True)
        self.assertFalse(self.judge()["success"])
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(sorted(post["prompt"] for post in self.posts[4:]), ["prompt-0", "prompt-1"])
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-3"]])

    def test_all_excluded_samples_cannot_produce_a_score(self):
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.add("prompt-0")
        self.assertTrue(self.infer()["success"])
        report = self.judge()
        self.assertFalse(report["success"])
        scorecard = read_json(self.cell_runs(report)[0] / "scorecard.json")
        self.assertIn("no scoreable samples", scorecard["stages"]["evaluate"]["error"])

    def test_privacy_rejection_continues_other_cases_and_is_not_resubmitted(self):
        self.count = 3
        self.rejected_prompts.add("prompt-0")
        self.assertTrue(self.infer(max_new_tasks=3)["success"])
        self.assertEqual(len(self.posts), 3)
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(scored["cells"][0]["metrics"], {"mean_index": 1.5})
        coverage = self.coverage(scored)
        self.assertEqual((coverage["scored_cases"], coverage["rejected_cases"]), (2, 1))
        self.assertEqual(coverage["excluded_samples"][0]["error_code"], self.rejection_code)
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 3)

    def test_authentication_failure_stops_all_new_submissions(self):
        self.count = 3
        self.post_failure = 401
        report = self.infer()
        self.assertFalse(report["success"])
        self.assertEqual(len(self.posts), 1)
        errors = read_json(self.cell_runs(report)[0] / "evidence" / "inference-errors.json")
        self.assertIn("HTTP 401", json.dumps(errors))

    def test_scoring_group_exclusions_keep_outputs_and_report_coverage(self):
        class GroupFixture(SplitFixture):
            id = "group-fixture"

            @classmethod
            def scoring_exclusions(cls, cases, unavailable):
                return {"case-1": "Partner case-0 is unavailable"} if "case-0" in unavailable else {}

        self.registry.register_benchmark(GroupFixture, source="fixture")
        self.count = 3
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.add("prompt-0")
        self.assertTrue(self.run_suite(self.config("infer", GroupFixture), stop_after="predict")["success"])
        result = self.judge(benchmark=GroupFixture)
        self.assertTrue(result["success"], result)
        self.assertEqual(SplitFixture.scored, [["case-2"]])
        coverage = self.coverage(result)
        self.assertEqual((coverage["selected_cases"], coverage["scored_cases"], coverage["unscored_cases"]),
                         (3, 1, 1))
        self.assertEqual(coverage["excluded_samples"][1]["category"], "incomplete_group")
        self.assertIn("incomplete scoring groups", coverage["note"])
        self.assertEqual(len(self.posts), 3)
