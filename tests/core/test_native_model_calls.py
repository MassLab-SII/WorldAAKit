from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from model_fixtures import as_request
from worldaakit.contracts import Artifact, Request
from worldaakit.options import Option
from worldaakit.io import read_json, stable_hash, write_json
from worldaakit._engine.invocation import InvocationError, invoke_model
from worldaakit._engine.predictions import PredictionRecorder, predict_batch
from worldaakit._engine.worker import WorkerContext
from worldaakit.models import cosmos3_official as _cosmos3_official
from worldaakit.models._shared.media import MediaModel
from worldaakit.models.lingbot_world_v2 import LingBotWorldV2CausalFast, LingBotWorldV2CausalPretrain, SOURCE_REVISION
from worldaakit.models.wan2p2 import Wan2p2I2VA14BOfficial


class PartialMediaModel(MediaModel):
    id = "partial-media"
    options = {"fail_cases": Option()}
    protocol = "test.media"
    inputs = {"prompt": "core.text"}
    outputs = {"media": "core.binary"}
    runtime_id = "core"

    def _load_generator(self, request):
        if self.options.get("fail_load"):
            raise RuntimeError("model could not load")

        def generate(request, output):
            if output.is_file():
                return
            if request.case_id in self.options.get("fail_cases", ()):
                raise ValueError("sample failed")
            output.write_bytes(b"media")
        return generate


class NativeModelCallTest(unittest.TestCase):
    def test_media_records_reject_wrong_identity_and_conflicting_duplicates(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as directory:
            model = PartialMediaModel({"checkpoint": directory})
            context = SimpleNamespace(run_dir=Path(directory))
            model.start(context)
            request = Request("case", "default", {"prompt": Artifact.value("core.text", "prompt")}, ("media",), id="r")
            bundle = model.invoke(request)
            recorder = PredictionRecorder(model, (request,))
            recorder.record(request, bundle)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                recorder.record(request, replace(bundle, timings={"inference_seconds": 100}))
            for invalid in (replace(bundle, case_id="wrong"), replace(bundle, request_id="wrong")):
                with self.assertRaises(ValueError):
                    recorder.record(request, invalid)
            self.assertEqual(len(recorder.results()), 1)

    def test_lingbot_bundle_keeps_generation_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = LingBotWorldV2CausalPretrain({"checkpoint": directory})
            request = as_request({"inputs": {"prompt": {"data": "go"}, "image": {"uri": "/frame.png"}}})
            output = root / "video.mp4"
            output.write_bytes(b"video")
            write_json(output.with_suffix(".json"), {"source_revision": SOURCE_REVISION, "generation": {"steps": 40}})
            bundle = model._artifact_bundle(request, output, 1)
            self.assertEqual(bundle.provenance["source_revision"], SOURCE_REVISION)
            self.assertEqual(bundle.provenance["generation"], {"steps": 40})

    def test_failed_shard_returns_completed_media_through_generic_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def command(arguments, **kwargs):
                subprocess.run(
                    [sys.executable, *arguments], check=True, capture_output=True,
                    env={**os.environ, **kwargs["environment"]},
                )

            context = SimpleNamespace(run_dir=root, command=command)
            model = PartialMediaModel({"checkpoint": directory, "gpus": 2, "fail_cases": ["a"]})
            requests = tuple(Request(
                case_id=name, endpoint="default", inputs={"prompt": Artifact.value("core.text", name)}, outputs=("media",),
            ) for name in "abcd")
            with self.assertRaises(InvocationError) as failure:
                invoke_model(context, model, requests)
            completed = failure.exception.predictions
            self.assertEqual([bundle.case_id for bundle in completed], ["b", "c", "d"])
            times = {bundle.outputs["media"].uri: Path(bundle.outputs["media"].uri).stat().st_mtime_ns
                     for bundle in completed}
            model.options["fail_cases"] = []
            retry, = invoke_model(context, model, requests[:1])
            self.assertEqual(retry.case_id, "a")
            self.assertTrue(all(Path(path).stat().st_mtime_ns == modified for path, modified in times.items()))

            model.options["fail_load"] = True
            with self.assertRaises(InvocationError) as failed_load:
                invoke_model(context, model, requests)
            self.assertEqual(failed_load.exception.predictions, ())
            self.assertTrue(all(Path(path).is_file() for path in times))


    def test_local_failure_keeps_completed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            context = WorkerContext({"run_dir": directory, "work_dir": directory})
            model = PartialMediaModel({"checkpoint": directory, "fail_cases": ["a"]})
            model.start(context)
            requests = tuple(Request(name, "default", {"prompt": Artifact.value("core.text", name)}, ("media",)) for name in "ab")
            path = Path(directory) / "partial.json"
            with self.assertRaisesRegex(InvocationError, "sample failed") as failure:
                predict_batch(context, model, requests, path=path, call_id="call")
            self.assertEqual([bundle.case_id for bundle in failure.exception.predictions], ["b"])
            self.assertEqual(read_json(path)["errors"][0]["case_id"], "a")
            self.assertFalse(list(Path(directory).glob("**/responses.json")))
            model.close()
            context.close()

    def test_cosmos_cli_keeps_arguments_and_normal_exit_semantics(self):
        original = sys.argv
        arguments = ["--keep-going", "--no-guardrails", "-i", "/inputs.jsonl"]
        for exit_code in (None, 0, 2):
            def run_module(module, *, run_name):
                self.assertEqual(module, "cosmos_framework.scripts.inference")
                self.assertEqual(run_name, "__main__")
                self.assertEqual(sys.argv[1:], arguments)
                raise SystemExit(exit_code)

            with (
                self.subTest(exit_code=exit_code),
                patch.dict("os.environ", {"COSMOS_WAN_VAE_PATH": "/vae", "COSMOS_AVAE_DIR": "/audio"}),
                patch.object(_cosmos3_official.importlib, "import_module"),
                patch.object(_cosmos3_official, "install_local_assets") as assets,
                patch.object(_cosmos3_official.runpy, "run_module", side_effect=run_module),
            ):
                if exit_code:
                    with self.assertRaises(SystemExit):
                        _cosmos3_official.generate_batch({"arguments": arguments})
                else:
                    _cosmos3_official.generate_batch({"arguments": arguments})
                self.assertIs(sys.argv, original)
                self.assertEqual(assets.call_args.args[1:], ("/vae", "/audio"))


    def test_lingbot_fast_parameter_schema_is_its_own_and_unchanged(self):
        # The endpoint parameter schema is part of the predict identity.
        self.assertEqual(LingBotWorldV2CausalFast.spec().endpoints["i2v"].parameters, {
            "type": "object", "additionalProperties": False,
            "properties": {"seconds": {"type": "integer", "const": 5}, "seed": {"type": "integer"},
                           "frames": {"type": "integer", "const": 81}, "fps": {"type": "integer", "const": 16},
                           "prompt_setting": {"type": "string"}}})

    def test_lingbot_cached_samples_skip_loading_the_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"name": f"sample-{i}", "prompt": f"prompt-{i}"} for i in range(2)]
            for row in rows:
                write_json(root / row["name"] / "sample_args.json", row)
                (root / row["name"] / "vision.mp4").write_bytes(b"cached")
            dist = MagicMock()
            wan = SimpleNamespace(WanI2VCausal=MagicMock())
            modules = {"torch": SimpleNamespace(distributed=dist, cuda=MagicMock()), "torch.distributed": dist,
                "wan": wan, "wan.configs": SimpleNamespace(WAN_CONFIGS={"i2v-A14B": object()}, MAX_AREA_CONFIGS={}),
                "wan.distributed.util": SimpleNamespace(init_distributed_group=MagicMock()),
                "wan.utils.utils": SimpleNamespace(save_video=MagicMock())}
            model = LingBotWorldV2CausalFast({"repo": directory})
            with patch.dict(sys.modules, modules), patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "8"}):
                generate = model._load_generator(None)
                for row in rows:
                    with patch.object(model, "sample", return_value=row):
                        generate(None, root / row["name"] / "vision.mp4")
                model.close()
            self.assertEqual(dist.broadcast_object_list.call_count, 2)
            wan.WanI2VCausal.assert_not_called()
            dist.destroy_process_group.assert_called_once()

    def test_wan_a14b_keeps_native_paths_and_one_distributed_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = Wan2p2I2VA14BOfficial({"checkpoint": directory, "environment": "wan-env"})
            spec = model.execution["predict"]
            self.assertEqual((spec.launcher, spec.gpus_per_replica, spec.shard), ("torchrun", 4, False))
            request = as_request({"inputs": {"prompt": {"data": "go"}, "image": {"uri": "/image.png"}}})
            self.assertIsNone(spec.cwd)
            with patch("worldaakit.models.wan2p2.checkpoint_identity", return_value={}):
                model.start(SimpleNamespace(run_dir=root))
            output = model._output_path(model._batch_directory(), request)
            self.assertEqual(output, root / "model" / model.id / f"{stable_hash(request.to_dict())[:16]}.mp4")
            def generate(request, output):
                output.write_bytes(b"v" * 1025)
            with patch.object(model, "_load_generator", return_value=generate):
                bundle = model.invoke(request)
            self.assertGreaterEqual(bundle.timings["inference_seconds"], 0)
            self.assertEqual(bundle.provenance["model"], model.id)
            self.assertEqual(bundle.provenance["source"]["revision"], model.code_revision)
            self.assertTrue(bundle.provenance["source"]["bundled"])

    def test_wan_a14b_rank_failure_does_not_enter_another_collective(self):
        from PIL import Image

        for rank in (0, 1):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                image = root / "frame.png"
                Image.new("RGB", (16, 16)).save(image)
                dist = MagicMock()
                dist.is_initialized.return_value = True
                pipeline = MagicMock()
                pipeline.generate.side_effect = RuntimeError("collective failed")
                config = SimpleNamespace(sample_guide_scale=5, sample_shift=5)
                modules = {
                    "torch": SimpleNamespace(distributed=dist, cuda=MagicMock()),
                    "torch.distributed": dist,
                    "worldaakit.models._backends.wan2p2._vendor": SimpleNamespace(WanI2V=MagicMock(return_value=pipeline)),
                    "worldaakit.models._backends.wan2p2._vendor.configs": SimpleNamespace(WAN_CONFIGS={"i2v-A14B": config}, MAX_AREA_CONFIGS={"480*832": 399360}),
                    "worldaakit.models._backends.wan2p2._vendor.distributed.util": SimpleNamespace(init_distributed_group=MagicMock()),
                    "worldaakit.models._backends.wan2p2._vendor.utils.utils": SimpleNamespace(save_video=MagicMock()),
                }
                job = {"model": {"checkpoint": directory},
                       "responses": str(root / "responses.json"), "requests": [{
                           "id": "r", "case_id": "case", "output_path": str(root / "video.mp4"),
                           "inputs": {"prompt": {"data": "prompt"}, "image": {"uri": str(image)}},
                       }]}
                with (
                    patch.dict(sys.modules, modules),
                    patch.dict(os.environ, {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2"}),
                    self.assertRaisesRegex(RuntimeError, "collective failed"),
                ):
                    model = Wan2p2I2VA14BOfficial({"checkpoint": directory})
                    item = as_request(job["requests"][0])
                    generate = model._load_generator(item)
                    generate(item, root / "video.mp4")
                dist.barrier.assert_called_once()  # Only model initialization synchronized.
                dist.destroy_process_group.assert_not_called()
                self.assertFalse((root / "video.mp4").exists())


if __name__ == "__main__":
    unittest.main()
