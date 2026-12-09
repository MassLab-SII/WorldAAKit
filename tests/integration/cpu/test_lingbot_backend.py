"""Exercise the bundled sampler and causal network with small CPU inputs."""

from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from model_fixtures import as_request

pytestmark = pytest.mark.integration

BACKEND_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "torchvision", "diffusers", "easydict", "ftfy", "imageio")
)


@unittest.skipUnless(BACKEND_AVAILABLE, "optional LingBot inference dependencies")
class LingBotBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from worldaakit.models.lingbot_world_v2 import load_backend

        cls.torch = torch
        with patch.object(torch.cuda, "current_device", side_effect=AssertionError):
            cls.backend = load_backend()

    def test_no_camera_sampler_runs_40_steps_per_chunk_with_native_cfg(self):
        from PIL import Image
        from worldaakit.models.lingbot_world_v2 import NEGATIVE_PROMPT
        from worldaakit.models.lingbot_world_v2 import generation_kwargs

        torch, backend = self.torch, self.backend

        class TinyDiT:
            config = SimpleNamespace(num_layers=1, num_heads=1, dim=4)
            calls = 0

            def __call__(self, x, context, dit_cond_dict, **kwargs):
                if dit_cond_dict is not None:
                    raise AssertionError("camera conditioning must remain absent")
                self.calls += 1
                return [torch.full_like(x[0], 2 if context[0].sum() else 1)]

        class TinyVAE:
            def encode(self, videos):
                _, frames, h, w = videos[0].shape
                return [torch.zeros(16, (frames - 1) // 4 + 1, h // 8, w // 8)]

            def decode(self, latents):
                _, frames, h, w = latents[0].shape
                return [torch.zeros(3, (frames - 1) * 4 + 1, h * 8, w * 8)]

        class RecordingScheduler(backend.FlowUniPCMultistepScheduler):
            steps, shifts, predictions = [], [], []

            def set_timesteps(self, num_inference_steps, **kwargs):
                self.steps.append(num_inference_steps)
                self.shifts.append(kwargs["shift"])
                return super().set_timesteps(num_inference_steps, **kwargs)

            def step(self, model_output, *args, **kwargs):
                self.predictions.append(model_output.clone())
                return super().step(model_output, *args, **kwargs)

        pipe = backend.WanI2VCausal.__new__(backend.WanI2VCausal)
        pipe.device, pipe.rank, pipe.sp_size = torch.device("cpu"), 0, 1
        pipe.vae_stride, pipe.patch_size = (4, 8, 8), (1, 2, 2)
        pipe.num_train_timesteps, pipe.t5_cpu = 1000, True
        pipe.param_dtype = pipe.pipe_dtype = torch.float32
        pipe.model, pipe.vae = TinyDiT(), TinyVAE()
        prompts = []

        def encode_text(texts, device):
            prompts.extend(texts)
            return [
                torch.zeros(2, 4) if texts == [NEGATIVE_PROMPT] else torch.ones(2, 4)
            ]

        pipe.text_encoder = encode_text
        kwargs = generation_kwargs(as_request(
            {
                "endpoint": "i2v",
                "inputs": {
                    "prompt": {"data": "A ball falls."},
                    "image": {"uri": "/frame.png"},
                },
                "parameters": {"max_area": 1024},
            }
        ))
        with (
            patch.object(torch.amp, "autocast", return_value=nullcontext()),
            patch.object(backend, "FlowUniPCMultistepScheduler", RecordingScheduler),
            patch.object(backend, "tqdm", side_effect=lambda values, **kw: values),
        ):
            video = pipe.generate(img=Image.new("RGB", (32, 32)), **kwargs)
        self.assertEqual(video.shape, (3, 77, 32, 32))
        self.assertEqual(prompts, ["A ball falls.", NEGATIVE_PROMPT])
        self.assertEqual(RecordingScheduler.steps, [40] * 5)
        self.assertEqual(RecordingScheduler.shifts, [10.0] * 5)
        self.assertEqual(len(RecordingScheduler.predictions), 200)
        # uncond 1 + CFG 5 * (cond 2 - uncond 1)
        self.assertTrue(
            all(torch.all(pred == 6) for pred in RecordingScheduler.predictions)
        )
        self.assertEqual(pipe.model.calls, 410)
        with self.assertRaisesRegex(ValueError, "camera trajectory"):
            pipe.generate("prompt", None, action_path="/camera")

    def test_sequence_parallel_forward_matches_single_rank_causal_network(self):
        from worldaakit.models._backends.lingbot_world_v2._vendor.distributed import (
            sequence_parallel as sp,
        )
        from worldaakit.models._backends.lingbot_world_v2._vendor.modules import (
            model_causal as network,
        )

        torch = self.torch
        model = network.WanModelCausal(
            model_type="i2v",
            in_dim=36,
            dim=24,
            ffn_dim=48,
            freq_dim=8,
            text_dim=8,
            text_len=4,
            out_dim=16,
            num_heads=2,
            num_layers=1,
        ).eval()
        # The official head starts at zero; make this comparison numerically informative.
        with torch.no_grad():
            model.head.head.weight.normal_(std=0.02)
        parallel = deepcopy(model)
        parallel.forward = MethodType(sp.sp_dit_forward_causal, parallel)
        parallel.blocks[0].self_attn.forward = MethodType(
            sp.sp_attn_forward_causal, parallel.blocks[0].self_attn
        )
        pipe = self.backend.WanI2VCausal.__new__(self.backend.WanI2VCausal)
        caches = [
            (
                pipe._initialize_self_kv_cache(1, [1, 32, 2, 12], torch.float32, "cpu"),
                pipe._initialize_crossattn_cache_pretrain(
                    1, [1, 4, 2, 12], torch.float32, "cpu"
                ),
            )
            for _ in range(2)
        ]

        def cpu_attention(q, k, v, **kwargs):
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)

        with (
            torch.no_grad(),
            patch.object(torch.amp, "autocast", return_value=nullcontext()),
            patch.object(torch.distributed, "get_world_size", return_value=1),
            patch.object(torch.distributed, "get_rank", return_value=0),
            patch.object(network, "attention", side_effect=cpu_attention),
            patch.object(network, "flash_attention", side_effect=cpu_attention),
            patch.object(sp, "flash_attention", side_effect=cpu_attention),
        ):
            for start in (0, 16):
                inputs = dict(
                    x=[torch.randn(16, 4, 4, 4)],
                    y=[torch.randn(20, 4, 4, 4)],
                    t=torch.tensor([500.0]),
                    context=[torch.randn(2, 8)],
                    seq_len=16,
                    dit_cond_dict=None,
                    current_start=start,
                )
                outputs = [
                    current(**inputs, kv_cache=kv, crossattn_cache=cross)[0]
                    for current, (kv, cross) in zip((model, parallel), caches)
                ]
                torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)
            for name in ("k", "v", "global_end_index", "local_end_index"):
                torch.testing.assert_close(caches[0][0][0][name], caches[1][0][0][name])


if __name__ == "__main__":
    unittest.main()
