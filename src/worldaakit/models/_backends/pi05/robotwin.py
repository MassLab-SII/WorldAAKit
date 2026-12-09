"""The community pi05 RoboTwin checkpoint in the model's own session: LeRobot's pi05 policy with
its saved pre- and post-processors.

Each call takes the three cameras, the 14-D joint state and the raw instruction and returns one
14-D joint action from the policy's action queue. The sampling RNG is seeded before loading;
``reset`` returns to its state after loading, as a newly launched server would, and
``rng_state`` snapshots or restores it so a harness can continue the stream across episodes.
"""
import atexit
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# The policy's camera features, by the ports that carry them.
CAMERAS = {"head_image": "cam_high", "left_wrist_image": "cam_left_wrist", "right_wrist_image": "cam_right_wrist"}


def compiler_cache(checkpoint, torch):
    """Only publish caches when both source and checkpoint identities are verified."""
    root = os.environ.get("WORLDAAKIT_COMPILE_CACHE_ROOT")
    source = os.environ.get("WORLDAAKIT_POLICY_SOURCE_FINGERPRINT")
    if not root or not source:
        return None
    checkpoint = Path(checkpoint).resolve()
    receipt = None
    for parent in (checkpoint, *checkpoint.parents):
        path = parent / ".massworld-download-complete.json"
        if path.is_file():
            receipt = json.loads(path.read_text())
            break
    if not receipt or receipt.get("status") != "verified" or not receipt.get("fingerprint"):
        print(json.dumps({"event": "compile_cache_private", "reason": "no verified checkpoint fingerprint"}), flush=True)
        return None
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                     text=True, timeout=10).strip().splitlines()
    versions = {}
    for name in ('torch', 'triton', 'transformers', 'safetensors', 'numpy'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    identity = {'schema': 1, 'checkpoint': receipt['fingerprint'], 'policy_source': source,
                'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256((checkpoint/'config.json').read_bytes()).hexdigest(),
                'python': sys.version, 'packages': versions, 'cuda': torch.version.cuda,
                'device_capability': list(torch.cuda.get_device_capability()), 'driver': sorted(set(driver))}
    from .compile_cache import CompileCache as cache_type
    cache = cache_type(root, identity, os.environ.get('WORLDAAKIT_COMPILE_CACHE_SLOT', 'default'),
                       os.environ['TORCHINDUCTOR_CACHE_DIR'])
    os.environ.update(cache.environment)
    atexit.register(cache.close)
    print(json.dumps({'event': 'compiler_cache', **cache.receipt}), flush=True)
    return cache


def observation_batch(inputs):
    import numpy as np
    import torch
    from PIL import Image

    state = np.asarray(inputs["joint_state"].data, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("pi05 RoboTwin requires finite 14D joint state")
    batch = {"observation.state": torch.from_numpy(state.copy()), "task": str(inputs["prompt"].data)}
    for port, feature in CAMERAS.items():
        image = np.asarray(Image.open(inputs[port].uri).convert("RGB")).copy()
        batch["observation.images." + feature] = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    return batch


class SavedPolicy:
    def __init__(self, checkpoint, tokenizer, seed):
        import torch
        from safetensors.torch import load_file
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        torch.manual_seed(seed)
        cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        if cfg.type != "pi05" or cfg.n_action_steps != cfg.chunk_size or cfg.chunk_size != 50:
            raise ValueError("checkpoint must retain its 50-step pi05 action chunk")
        if cfg.use_proprioceptive_memory or cfg.use_visual_memory:
            raise ValueError("this checkpoint does not use memory extensions")
        self.compile_cache = compiler_cache(checkpoint, torch) if cfg.compile_model else None
        cfg.device = "cuda"
        self.policy = PI05Policy(cfg).eval()
        raw = load_file(str(Path(checkpoint) / "model.safetensors"), device="cpu")
        fixed = self.policy._fix_pytorch_state_dict_keys(raw, cfg)
        state = {k if k.startswith("model.") else "model." + k: v for k, v in fixed.items()}
        self.policy.load_state_dict(state, strict=True)
        for name, value in self.policy.named_parameters():
            if not torch.isfinite(value).all().item():
                raise ValueError("nonfinite checkpoint parameter: " + name)
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=checkpoint,
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer},
                                    "device_processor": {"device": "cuda"}})
        self.step = 0
        self.loaded = self.rng_state()
        print(json.dumps({"event": "weights_loaded_strictly", "keys": len(state), "checkpoint": checkpoint,
            "tokenizer": tokenizer, "chunk_size": cfg.chunk_size, "denoise_steps": cfg.num_inference_steps,
            "seed": seed, "compile_model": cfg.compile_model, "compile_mode": cfg.compile_mode}), flush=True)

    def reset(self):
        """A fresh policy: empty action queues and the sampling RNG as loading left it."""
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        self.rng_state(self.loaded)
        self.step = 0

    def rng_state(self, restore=None):
        """The torch CPU and CUDA RNG states (``torch_rng_v1``), after restoring ``restore`` when given."""
        import torch

        if restore is not None:
            if restore.get("format") != "torch_rng_v1" or len(restore["cuda"]) != torch.cuda.device_count():
                raise ValueError("incompatible pi05 policy RNG state")

            def decode(text):
                return torch.tensor(list(base64.b64decode(text, validate=True)), dtype=torch.uint8)
            torch.set_rng_state(decode(restore["cpu"]))
            torch.cuda.set_rng_state_all([decode(value) for value in restore["cuda"]])

        def encode(value):
            return base64.b64encode(bytes(value.cpu().tolist())).decode("ascii")
        return {"format": "torch_rng_v1", "cpu": encode(torch.get_rng_state()),
                "cuda": [encode(value) for value in torch.cuda.get_rng_state_all()]}

    def action(self, inputs):
        import torch
        started = time.monotonic()
        batch = self.pre(observation_batch(inputs))
        with torch.inference_mode():
            action = self.post(self.policy.select_action(batch)).detach().cpu().reshape(-1)
        if tuple(action.shape) != (14,) or not torch.isfinite(action).all():
            raise ValueError("pi05 produced invalid joint action")
        self.step += 1
        if self.step == 1:
            print(json.dumps({"event": "first_inference_completed", "elapsed_seconds": time.monotonic()-started}), flush=True)
        return action.tolist()
