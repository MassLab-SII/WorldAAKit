from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from worldaakit.benchmarks._judge_template import Qwen3VL8BInstruct
from worldaakit.contracts import Artifact, Request
from worldaakit.models.cosmos3 import Cosmos3Edge
from worldaakit.models.hf_chat import HFChat


@pytest.mark.parametrize("adapter", [Cosmos3Edge.implementation_for("chat"), HFChat, Qwen3VL8BInstruct])
@pytest.mark.parametrize(("generated", "eos", "forced_eos", "reason"), [
    ([2], 2, None, "stop"),
    ([7], None, None, "stop"),
    ([7, 3], [2, 3], None, "stop"),
    ([7, 8], [2, 3], None, "length"),
    ([7, 8], None, None, "length"),
    ([7, 2], 2, 2, "length"),
])
def test_local_chat_records_generation_end(adapter, generated, eos, forced_eos, reason):
    torch = pytest.importorskip("torch")
    prompt = torch.tensor([[2, 5, 6]])

    class Inputs(dict):
        input_ids = prompt

        def to(self, device):
            return self

    inputs = Inputs(input_ids=prompt)
    processor = Mock(return_value=inputs)
    processor.apply_chat_template.side_effect = lambda *a, tokenize, **kw: inputs if tokenize else "prompt"
    processor.decode.return_value = "answer"
    processor.batch_decode.return_value = ["answer"]
    model = Mock(device="cpu", generation_config=SimpleNamespace(eos_token_id=eos, forced_eos_token_id=forced_eos))
    model.named_modules.return_value = []
    output = torch.cat((prompt, torch.tensor([generated])), dim=1)
    def generate(**kwargs):
        assert kwargs["max_new_tokens"] == 2
        return SimpleNamespace(sequences=output) if kwargs.get("return_dict_in_generate") else output

    model.generate.side_effect = generate
    frontend = adapter({"checkpoint": "."})
    if adapter is Qwen3VL8BInstruct:
        frontend.start(SimpleNamespace())
        frontend._model, frontend._processor = model, processor
        request = Request("case", "default", {"prompt": Artifact.value("core.text", "question")},
                          ("text",), parameters={"max_tokens": 2})
        prediction = frontend.invoke(request)
        assert prediction.outputs["text"].data == "answer"
    else:
        frontend.model, frontend.processor = model, processor
        messages = Artifact.value("core.json", [{"role": "user", "content": "question"}])
        endpoint = "chat" if "chat" in adapter.spec().endpoints else "default"
        request = Request("case", endpoint, {"messages": messages}, ("message",), parameters={"max_tokens": 2})
        prediction = frontend.invoke(request)
        assert prediction.outputs["message"].data["content"] == "answer"
    assert prediction.provenance["finish_reason"] == reason


@pytest.mark.parametrize(("thinking", "suffix", "expected"), [
    (True, [], ""),
    (False, [], ""),
    (True, [3, 5], "B"),
])
def test_local_chat_only_answers_after_the_last_thinking_block(thinking, suffix, expected):
    torch = pytest.importorskip("torch")
    chat = HFChat({"checkpoint": ".", "enable_thinking": thinking})
    chat.processor = Mock(return_value={"input_ids": torch.tensor([[1]])})
    chat.processor.apply_chat_template.return_value = "prompt"
    chat.processor.tokenizer.convert_tokens_to_ids.return_value = 3

    def decode(tokens, *, skip_special_tokens, **kwargs):
        pieces = {2: "<think>", 3: "</think>", 5: "B", 6: "A"}
        return "".join(pieces[t] for t in tokens.tolist() if not skip_special_tokens or t not in (2, 3))

    chat.processor.decode.side_effect = decode
    chat.model = Mock(device="cpu")
    chat.model.named_modules.return_value = []
    chat.model.generate.return_value = torch.tensor([[1, 2, 5, 3, 2, 6, *suffix]])
    messages = Artifact.value("core.json", [{"role": "user", "content": "question"}])
    request = Request("case", "default", {"messages": messages}, ("message",), {})
    result = chat.invoke(request)
    assert result.provenance["raw_text"] == "<think>B</think><think>A" + ("</think>B" if suffix else "")
    assert result.outputs["message"].data["content"] == expected


def test_hf_chat_registry_and_checkpoint_identity(tmp_path, registry):
    assert "hf-chat" in registry.model_ids()
    assert registry.model("hf-chat") is HFChat

    small = tmp_path / "qwen3.8-9b"
    large = tmp_path / "qwen3.8-27b"
    small.mkdir()
    large.mkdir()
    (small / "config.json").write_text('{"hidden_size": 4096}\n', encoding="utf-8")
    (large / "config.json").write_text('{"hidden_size": 5120}\n', encoding="utf-8")

    small_id = HFChat({"checkpoint": str(small)}).content_identity()
    large_id = HFChat({"checkpoint": str(large)}).content_identity()
    assert small_id["checkpoint"] == str(small.resolve())
    assert large_id["checkpoint"] == str(large.resolve())
    assert small_id["config_sha256"] != large_id["config_sha256"]

    (small / "config.json").write_text('{"hidden_size": 4096, "rev": 2}\n', encoding="utf-8")
    updated_id = HFChat({"checkpoint": str(small)}).content_identity()
    assert updated_id["config_sha256"] != small_id["config_sha256"]
