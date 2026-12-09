import importlib.util
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from worldaakit.benchmarks._backends.phyground.judge import PHYJUDGE_REVISION
from worldaakit.benchmarks._backends.phyground.merge import ensure_merged_judge as merge_judge, merge

pytestmark = pytest.mark.integration


def ensure_merged_judge(base, adapter, output=None, revision=PHYJUDGE_REVISION):
    return merge_judge(base, adapter, output, revision=revision)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "torch and safetensors are required for PhyJudge merge tests",
)
class PhyJudgeMergeTest(unittest.TestCase):
    def make_checkpoints(self, root, *, use_rslora=False):
        import torch
        from safetensors.torch import save_file

        base, adapter = root / "base", root / "adapter"
        base.mkdir()
        adapter.mkdir()
        targets = (
            "model.visual.merger.linear_fc1.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        )
        weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
        a = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]])
        b = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        lora = {}
        weight_map = {}
        for i, target in enumerate(targets):
            shard = f"model-{i:05d}.safetensors"
            save_file({target: weight, f"untouched-{i}": weight.clone()}, str(base / shard))
            weight_map[target] = shard
            weight_map[f"untouched-{i}"] = shard
            prefix = "base_model.model." + target.removesuffix(".weight")
            lora[prefix + ".lora_A.weight"] = a.clone()
            lora[prefix + ".lora_B.weight"] = b.clone()
        (base / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        (base / "config.json").write_text('{"model_type": "qwen3_5"}')
        (base / "tokenizer_config.json").write_text('{"fixture": true}')
        (adapter / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 2,
                    "lora_alpha": 4,
                    "use_rslora": use_rslora,
                }
            )
        )
        save_file(lora, str(adapter / "adapter_model.safetensors"))
        return base, adapter, weight, a, b, weight_map

    def test_all_vision_and_linear_attention_targets_merge_in_fp32(self):
        import torch
        from safetensors.torch import load_file

        for rslora in (False, True):
            with (
                self.subTest(rslora=rslora),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                base, adapter, weight, a, b, weight_map = self.make_checkpoints(
                    root, use_rslora=rslora
                )
                output = root / "merged"
                merge(base, adapter, output)
                scale = 4 / (2**0.5) if rslora else 2
                expected = (weight.float() + scale * (b @ a)).to(weight.dtype)
                for name, shard in weight_map.items():
                    actual = load_file(str(output / shard))[name]
                    torch.testing.assert_close(
                        actual,
                        weight if name.startswith("untouched") else expected,
                        rtol=0,
                        atol=0,
                    )
                    self.assertEqual(actual.dtype, weight.dtype)
                    torch.testing.assert_close(
                        load_file(str(base / shard))[name], weight, rtol=0, atol=0
                    )
                for name in (
                    "config.json",
                    "tokenizer_config.json",
                    "model.safetensors.index.json",
                ):
                    self.assertEqual(
                        (output / name).read_bytes(), (base / name).read_bytes()
                    )

    def test_missing_target_never_publishes_partial_checkpoint(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter, *_ = self.make_checkpoints(root)
            path = adapter / "adapter_model.safetensors"
            weights = load_file(str(path))
            prefix = next(
                k.removesuffix(".lora_A.weight")
                for k in weights
                if k.endswith(".lora_A.weight")
            )
            weights["base_model.model.missing.lora_A.weight"] = weights[
                prefix + ".lora_A.weight"
            ].clone()
            weights["base_model.model.missing.lora_B.weight"] = weights[
                prefix + ".lora_B.weight"
            ].clone()
            save_file(weights, str(path))
            output = root / "merged"
            with self.assertRaisesRegex(RuntimeError, "LoRA targets not found"):
                ensure_merged_judge(base, adapter, output)
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob("merged.tmp-*")), [])

    def test_parallel_workers_share_one_merge_and_detect_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter, *_ = self.make_checkpoints(root)
            output = root / "merged"
            with patch(
                "worldaakit.benchmarks._backends.phyground.merge.merge", wraps=merge
            ) as call:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    paths = list(
                        pool.map(
                            lambda _: ensure_merged_judge(base, adapter, output),
                            range(8),
                        )
                    )
                self.assertEqual(paths, [output.resolve()] * 8)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(ensure_merged_judge(base, adapter, output), output.resolve())
                self.assertEqual(call.call_count, 1)
            config = adapter / "adapter_config.json"
            data = json.loads(config.read_text())
            data["lora_alpha"] = 8
            config.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError, "different inputs"):
                ensure_merged_judge(base, adapter, output)

    def test_the_model_revision_keys_the_merge_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter, *_ = self.make_checkpoints(root)
            output = ensure_merged_judge(base, adapter, root / "merged")
            manifest = json.loads((output / "worldaakit-merge.json").read_text())
            # The value the merge recipe has always recorded: existing caches stay valid.
            self.assertEqual(manifest["revision"], "222c77403e30f7fa1b663834379cac1d5122fc42")
            with self.assertRaisesRegex(RuntimeError, "different inputs"):
                ensure_merged_judge(base, adapter, root / "merged", revision="another-release")

    def test_config_alone_does_not_count_as_completed_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter, *_ = self.make_checkpoints(root)
            output = root / "merged"
            output.mkdir()
            (output / "config.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                ensure_merged_judge(base, adapter, output)


if __name__ == "__main__":
    unittest.main()
