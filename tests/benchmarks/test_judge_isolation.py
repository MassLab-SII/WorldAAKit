"""Judge behavior belongs to the benchmark even when checkpoints coincide."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from worldaakit.benchmarks.dreamgenbench import DreamGenBench
from worldaakit.benchmarks.ewmbench import EWMBench
from worldaakit.benchmarks.wbench import WBench
from worldaakit.benchmarks.worldolympiad import WorldOlympiad


def test_native_judges_have_separate_implementations_and_outputs():
    wbench = WBench.scorers["vlm_judge"]
    local = next(choice for choice in wbench if choice[0].id == "qwen3-vl-8b-native")
    native = WorldOlympiad.scorers["judge"][0]
    assert native[0].id == local[0].id
    assert native[0].predict is not local[0].predict
    assert native[2] == ("message", "usage")
    assert local[2] == ("message",)


@pytest.mark.parametrize("caption", [False, True], ids=["dreamgenbench", "ewmbench"])
def test_qwen25_private_generation(tmp_path, monkeypatch, caption):
    # Exercise both inference paths with the same prompt token IDs and generated suffix.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    if caption:
        judge = EWMBench().scoring_backends["caption_judge"][0]
        reader = tmp_path / "submodel/qwen_vl_utils/vision_process.py"
        reader.parent.mkdir(parents=True)
        reader.write_text("def process_vision_info(messages, return_video_kwargs):\n"
                          "    return None, ['frames'], {'fps': [30]}\n")
        monkeypatch.setattr(judge, "source_path", lambda _: tmp_path)
        judge.context = SimpleNamespace(work_dir=tmp_path)
        frame = tmp_path / "one.jpg"
        frame.touch()
        inputs = {"frames": [SimpleNamespace(uri=frame)], "system": SimpleNamespace(data="system"),
                  "prompt": SimpleNamespace(data="caption")}
        params = {"total_pixels": 16056320, "min_pixels": 12544, "max_tokens": 2048}
    else:
        judge = DreamGenBench().scoring_backends["judge"][0]
        monkeypatch.setitem(sys.modules, "qwen_vl_utils",
                            SimpleNamespace(process_vision_info=lambda _: (None, ["video"])))
        inputs = {"content": SimpleNamespace(data=[{"type": "video", "index": 0}]),
                  "videos": [SimpleNamespace(uri="video.mp4")]}
        params = {}

    class Inputs(dict):
        input_ids = [[1, 2]]

    judge.processor = Mock()
    judge.processor.return_value.to.return_value = Inputs()
    judge.processor.batch_decode.return_value = ["verdict"]
    judge.model = Mock()
    judge.model.generate.return_value = [[1, 2, 3]]
    result = judge.predict(SimpleNamespace(inputs=inputs, parameters=params, outputs=("text",)))
    assert result == {"text": "verdict"}
    assert judge.processor.batch_decode.call_args.args[0] == [[3]]
    assert judge.processor.call_args.kwargs.get("fps") == ([30] if caption else None)
    judge.model.generate.assert_called_once_with(max_new_tokens=2048 if caption else 4)
