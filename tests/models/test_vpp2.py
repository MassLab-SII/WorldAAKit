"""VPP2's native inference mapping, media validation, and model/benchmark boundary."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from worldaakit.contracts import Artifact, Request
from worldaakit.models import vpp2
from worldaakit.models.vpp2 import VPP2Stage1
from worldaakit.registry import Registry
from worldaakit.suite import load_suite


def test_stage1_contract_and_full_rbench_config(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    for key in ("VPP2_REPO", "VPP2_CHECKPOINT", "VPP2_WAN_MODEL_DIR", "VPP2_ENV", "RBENCH_DATA"):
        monkeypatch.setenv(key, "/data/" + key)
    run = load_suite(root / "examples/rbench/vpp2-stage1.yaml").runs[0]
    assert Registry.discover(strict=True).model(run.model.id) is VPP2Stage1
    assert run.benchmark.id == "rbench-i2v" and not run.benchmark.options.get("limit")
    assert run.model.parameters["seed"] == 42
    endpoint = VPP2Stage1.spec().endpoint("i2v")
    p = endpoint.resolve_parameters(overrides=run.model.parameters)
    assert (p["frames"], p["fps"], p["steps"], p["guidance"], p["shift"], p["max_area"]) == (49, 6, 30, 4, 3, 99841)
    with pytest.raises(ValueError):
        endpoint.resolve_parameters(overrides={"frames": 17})
    with pytest.raises(ValueError):
        endpoint.resolve_parameters(overrides={"seconds": 5})
    runtime = VPP2Stage1(run.model.options).runtime_for_run()
    assert runtime.import_roots == {"vpp2": "{repo}/src"} and runtime.shard


@pytest.fixture
def native(tmp_path, monkeypatch):
    import av
    import numpy as np

    checkpoint = tmp_path / "stage1.pth"
    checkpoint.write_bytes(b"test checkpoint")
    monkeypatch.setattr(vpp2, "CHECKPOINT_SHA256", hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    monkeypatch.setattr(vpp2, "source_identity", lambda repo, expected: {"revision": expected})
    calls = {"loads": [], "predict": [], "count": 49}
    model = SimpleNamespace(eval=lambda: model, requires_grad_=lambda value: model)
    modules = {key: ModuleType(key) for key in (
        "torch", "vpp2", "vpp2.inference", "vpp2.models", "vpp2.models.wan21_14b",
        "vpp2.models.wan21_14b.wan21", "vpp2.utils", "vpp2.utils.video_io")}
    modules["torch"].bfloat16 = "bf16"

    def load(**kwargs):
        calls["loads"].append(kwargs)
        return model

    def parser():
        result = argparse.ArgumentParser()
        for name in ("checkpoint", "wan-model-dir", "image", "prompt", "negative-prompt"):
            result.add_argument("--" + name)
        for name in ("num-frames", "fps", "sampling-steps", "max-area", "seed"):
            result.add_argument("--" + name, type=int)
        for name in ("guidance-scale", "sigma-shift"):
            result.add_argument("--" + name, type=float)
        return result

    def predict(loaded, image, prompt, args, seed):
        assert loaded is model and image.mode == "RGB"
        calls["predict"].append((image.size, prompt, vars(args), seed))
        return [np.zeros((16, 32, 3), dtype=np.uint8)] * calls["count"]

    def save(frames, path, fps):
        with av.open(path, "w") as output:
            stream = output.add_stream("mpeg4", rate=fps)
            stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)

    modules["vpp2.inference"].build_parser = parser
    modules["vpp2.inference"].check_checkpoint = lambda *args: None
    modules["vpp2.inference"].predict_video = predict
    modules["vpp2.inference"].DIT_OVERRIDES = {"video_attention_mask_mode": "bidirectional"}
    modules["vpp2.models.wan21_14b.wan21"].Wan21VideoModel = SimpleNamespace(from_wan21_14b_pretrained=load)
    modules["vpp2.utils.video_io"].save_mp4 = save
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    image = tmp_path / "input.png"
    Image.new("RGB", (64, 48)).save(image)
    adapter = VPP2Stage1({"checkpoint": str(checkpoint), "repo": str(tmp_path), "wan_model_dir": str(tmp_path / "wan")})
    adapter.start(SimpleNamespace(run_dir=tmp_path))
    request = Request(id="input", case_id="sample", endpoint="i2v", outputs=("video",),
                      inputs={"image": Artifact.file("core.image", image), "prompt": Artifact("core.text", data="exact prompt")})
    return adapter, request, calls


def test_native_mapping_preserves_prompt_image_and_loads_model_once(native):
    import av

    adapter, request, calls = native
    bundle = adapter.predict(request)
    assert calls["predict"][0][:2] == ((64, 48), "exact prompt")
    args = calls["predict"][0][2]
    assert (args["num_frames"], args["fps"], args["sampling_steps"], args["guidance_scale"], args["sigma_shift"]) == (49, 6, 30, 4, 3)
    assert args["max_area"] == 99841 and args["negative_prompt"] == ""
    assert calls["loads"][0]["load_clip_encoder"] and calls["loads"][0]["load_text_encoder"]
    assert calls["loads"][0]["video_dit_config"]["video_attention_mask_mode"] == "bidirectional"
    with av.open(bundle.outputs["video"].uri) as container:
        assert float(container.streams.video[0].average_rate) == 6
        assert sum(1 for _ in container.decode(video=0)) == 49
    adapter.predict(request)
    assert len(calls["loads"]) == 1


def test_physics_iq_config_generates_33_frames_and_scores_first_five_seconds(native, monkeypatch, tmp_path):
    import av
    from worldaakit.benchmarks._backends.physics_iq._evaluator.run_physics_iq import prepare_generations

    root = Path(__file__).resolve().parents[2]
    for key in ("VPP2_REPO", "VPP2_CHECKPOINT", "VPP2_WAN_MODEL_DIR", "VPP2_ENV", "PHYSICS_IQ_ENV"):
        monkeypatch.setenv(key, "/data/" + key)
    run = load_suite(root / "examples/physics-iq-verified/physics-iq-vpp2-stage1-verified.yaml").runs[0]
    assert run.model.id == "vpp2-stage1-49f" and run.benchmark.id == "physics-iq-verified"
    assert not run.benchmark.options.get("limit") and run.benchmark.options["prompt_setting"] == "bpp"
    adapter, request, calls = native
    calls["count"] = 33
    request = replace(request, parameters=run.model.parameters)
    bundle = adapter.predict(request)
    assert calls["predict"][0][2]["num_frames"] == 33
    with av.open(bundle.outputs["video"].uri) as video:
        assert float(video.streams.video[0].average_rate) == 6
        assert sum(1 for _ in video.decode(video=0)) == 33
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe required for scoring preparation")
    source = tmp_path / "score-input"
    source.mkdir()
    shutil.copy2(bundle.outputs["video"].uri, source / "0001_demo.mp4")
    output = tmp_path / "score-trimmed"
    prepare_generations(str(source), str(output), 6)
    with av.open(str(output / "0001_demo.mp4")) as video:
        assert float(video.streams.video[0].average_rate) == 6
        assert sum(1 for _ in video.decode(video=0)) == 30


def test_rejects_wrong_frame_count_without_publishing_output(native):
    adapter, request, calls = native
    calls["count"] = 48
    with pytest.raises(ValueError, match="returned 48 frames"):
        adapter.predict(request)
    assert not list(adapter.context.run_dir.rglob("*.mp4"))


def test_rejects_wrong_checkpoint_before_native_loading(native):
    adapter, request, _ = native
    adapter.path("checkpoint").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        adapter.predict(request)
