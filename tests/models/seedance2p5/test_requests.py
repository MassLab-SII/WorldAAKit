from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from registry_fixture import builtin_registry
from repo_paths import EXAMPLES, ROOT

from worldaakit._engine.planner import bind
from worldaakit.api.driver import GenerationRejected
from worldaakit.benchmarks.phyground import PhyGround
from worldaakit.benchmarks.vbench2 import VBench2
from worldaakit.benchmarks.worldmodelbench import (
    WorldModelBenchI2V,
    WorldModelBenchT2V,
)
from worldaakit.cli import load_env
from worldaakit.contracts import Artifact
from worldaakit.io import read_json, write_json
from worldaakit.models.seedance2p5 import BASE_URL, DEFAULTS, MODEL_ID, Seedance2p5
from worldaakit.suite import load_suite

from .support import GATEWAY, SeedanceCase, response


class RequestTest(SeedanceCase):
    def test_discovery_and_all_four_benchmark_bindings(self):
        self.assertIs(builtin_registry().model("seedance2.5"), Seedance2p5)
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
        example = (ROOT / ".env.example").read_text()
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

    def test_public_examples_can_use_seedance_native_defaults(self):
        runs = []
        for filename in ("worldmodelbench/worldmodelbench_wan2.2-5b.yaml", "phyground/phyground_wan2.2-5b.yaml", "vbench2/vbench2_wan2.2-5b.yaml"):
            for run in load_suite(EXAMPLES / filename).runs:
                runs.append({
                    "model": {"id": Seedance2p5.id, "endpoint": run.model.endpoint},
                    "benchmark": {"id": run.benchmark.id, "options": dict(run.benchmark.options)},
                })
        config = self.root / "seedance-suite.json"
        write_json(config, {"runs": runs})
        suite = load_suite(config)
        self.assertEqual(
            [run.benchmark.id for run in suite.runs],
            ["worldmodelbench-t2v", "worldmodelbench-i2v", "phyground", "vbench2"],
        )
        registry = builtin_registry()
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
