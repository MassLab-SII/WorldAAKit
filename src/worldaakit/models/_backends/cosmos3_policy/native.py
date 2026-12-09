"""Cosmos 3 action world models run by cosmos-framework's own inference (OmniInference), as its
RoboLab action policy server samples them: UniPC, 4 steps, guidance 3, shift 5, one seed per call.

A request becomes exactly the training sample of the checkpoint's recipe, with the live observation
as frame 0, later frames and actions zero and no caption dropout; native generation denormalizes the
action rows once. RoboTwin samples are 33 rows (the 14-D state, then 32 future steps; mean-std
normalized, 15 fps) and the state row is dropped; RoboDojo samples are 32 future rows (quantile
normalized, 25 fps, no state). ``LocalEngine`` runs one GPU in this process; ``PairEngine`` runs a
two-rank FSDP group (``world2``) of the session's two GPUs.
"""

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np

from .codec import CHUNK, DIM, twin_observation

HERE = Path(__file__).resolve().parent
SAMPLER = {"guidance": 3., "guidance_interval": None, "num_steps": 4, "shift": 5.}
TWIN, DOJO = "robotwin", "robodojo"
_UNSET_DISTRIBUTED = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                      "GROUP_RANK", "ROLE_RANK", "NODE_RANK", "PET_NODE_RANK", "PET_NNODES", "PET_MASTER_ADDR",
                      "PET_MASTER_PORT")


def configure():
    """cosmos-framework at the pinned revision imports ``action.utils.image_augmentation``, which
    its tree lacks; the training runs added it from ``compat`` (training-only augmentation)."""
    import cosmos_framework.data.generator.action.utils as utils

    compat = str(HERE / "compat")
    if compat not in utils.__path__:
        utils.__path__.append(compat)


class StateFutureNormalizer:
    """RoboTwin's normalizer (training's ``twin_inputs.StateFutureNormalizer``): mean-std with the
    state statistics on row 0 of a 33-row sequence and the action statistics on the future rows."""

    def __init__(self, statistics):
        self.state = statistics["proprio"]
        self.future = statistics["action"]

    def _parameters(self, value):
        rows = value.shape[-2]
        assert value.shape[-1] == DIM and rows in (32, 33), value.shape
        mean = np.asarray(self.future["mean"], dtype=np.float64)[None].repeat(rows, 0)
        std = np.asarray(self.future["std"], dtype=np.float64)[None].repeat(rows, 0)
        if rows == 33:
            mean[0] = self.state["mean"]
            std[0] = self.state["std"]
        return mean, std + 1e-6

    def normalize_action(self, value):
        import torch

        assert value.device.type == "cpu"
        mean, scale = self._parameters(value)
        return torch.from_numpy(((value.numpy() - mean) / scale).astype(np.float32))

    def denormalize_action(self, value):
        import torch

        mean, scale = self._parameters(value)
        return (value.to(torch.float64) * torch.as_tensor(scale, device=value.device)
                + torch.as_tensor(mean, device=value.device)).to(torch.float32)


class QuantileNormalizer:
    """RoboDojo's normalizer (training's ``robodojo_native.QuantileNormalizer``): q01/q99 to [-1, 1]."""

    def __init__(self, stats):
        self.low = np.asarray(stats["q01"], dtype=np.float64)
        self.high = np.asarray(stats["q99"], dtype=np.float64)
        assert self.low.shape == self.high.shape == (DIM,)

    def normalize_action(self, a):
        import torch

        a = a.detach().cpu().numpy().astype(np.float32, copy=False)
        return torch.from_numpy(((a - self.low) / (self.high - self.low + 1e-6) * 2 - 1).astype(np.float32))

    def denormalize_action(self, a):
        import torch

        return torch.from_numpy(((a.detach().cpu().numpy() + 1) / 2 * (self.high - self.low + 1e-6)
                                 + self.low).astype(np.float32))


def pipeline(tokenizer):
    from cosmos_framework.data.generator.action.utils.transforms import ActionTransformPipeline
    from cosmos_framework.data.generator.processors import build_processor
    from cosmos_framework.utils.lazy_config import LazyCall as L

    return ActionTransformPipeline(tokenizer_config=L(build_processor)(tokenizer_type=str(tokenizer)),
                                   cfg_dropout_rate=0., max_action_dim=64, append_viewpoint_info=False,
                                   format_prompt_as_json=True)


class TwinInputs:
    """A RoboTwin request as its training sample (head 192x256 over both wrists at 96x128,
    reflection-padded to 320x256; the joint state on row 0)."""

    def __init__(self, normalization, tokenizer, domain_id):
        configure()
        self.normalizer = StateFutureNormalizer(json.loads(Path(normalization).read_text())["robotwin_all"])
        self.pipeline, self.domain_id = pipeline(tokenizer), int(domain_id)

    def __call__(self, inputs):
        import torch
        import torch.nn.functional as F
        import torchvision.transforms.functional as TF

        joints, images = twin_observation(inputs)
        views = [torch.from_numpy(v.copy()).permute(2, 0, 1).unsqueeze(0) for v in images]
        head = TF.resize(views[0], [192, 256], antialias=True)
        wrists = torch.cat([TF.resize(v, [96, 128], antialias=True) for v in views[1:]], dim=-1)
        first = F.pad(torch.cat([head, wrists], dim=-2), (0, 0, 16, 16), mode="reflect")[0]
        video = torch.zeros((3, 33, 320, 256), dtype=torch.uint8)
        video[:, 0] = first
        action = torch.zeros((33, DIM), dtype=torch.float32)
        action[0] = torch.from_numpy(joints.copy())
        sample = self.pipeline({"video": video, "action": action, "ai_caption": inputs["prompt"],
                                "viewpoint": "concat_view", "mode": "wam", "domain_id": torch.tensor(self.domain_id),
                                "conditioning_fps": torch.tensor(15, dtype=torch.long), "action_fps": 15.},
                               "256", action_normalizer=self.normalizer,
                               action_valid_mask=torch.ones(DIM, dtype=torch.bool))
        assert tuple(sample["video"].shape) == (3, 33, 320, 256) and tuple(sample["action"].shape) == (33, 64)
        assert sample["sequence_plan"].condition_frame_indexes_action == [0]
        assert sample["sequence_plan"].condition_frame_indexes_vision == [0]
        assert torch.count_nonzero(sample["action"][:, DIM:]) == 0
        return sample


class DojoInputs:
    """A RoboDojo request (prompt and three views; no state) as its training sample: each view
    192x256, both wrists at 96x128 under the head, reflection-padded to 320x256."""

    def __init__(self, normalization, tokenizer, domain_id):
        configure()
        from cosmos_framework.data.generator.action.utils.transforms import reflection_pad_to_target

        self.pad = reflection_pad_to_target
        self.normalizer = QuantileNormalizer(json.loads(Path(normalization).read_text())["robodojo_arx_x5"]["action"])
        self.pipeline, self.domain_id = pipeline(tokenizer), int(domain_id)

    def __call__(self, inputs):
        import torch
        import torchvision.transforms.functional as TF

        if not isinstance(inputs["prompt"], str) or not inputs["prompt"].strip():
            raise ValueError("RoboDojo requires a nonempty instruction")
        images = [np.asarray(inputs[name]) for name in ("head_image", "left_wrist_image", "right_wrist_image")]
        if any(v.dtype != np.uint8 or v.ndim != 3 or v.shape[2] != 3 or min(v.shape[:2]) <= 1 for v in images):
            raise ValueError("RoboDojo views must be HxWx3 uint8 images")
        views = [TF.resize(torch.from_numpy(v.copy()).permute(2, 0, 1).unsqueeze(0), [192, 256], antialias=True)
                 for v in images]
        bottom = torch.cat([TF.resize(v, [96, 128], antialias=True) for v in views[1:]], dim=-1)
        tiled = torch.cat([views[0], bottom], dim=-2).permute(1, 0, 2, 3).contiguous()  # (3, 1, 288, 256)
        tiled = self.pad({"video": tiled}, ["video"], True, 256, 320)["video"]
        assert tuple(tiled.shape) == (3, 1, 320, 256) and tiled.dtype == torch.uint8
        video = torch.zeros((3, 33, 320, 256), dtype=torch.uint8)
        video[:, :1] = tiled
        action = torch.zeros((CHUNK, DIM), dtype=torch.float32)
        sample = self.pipeline({"video": video, "action": action, "ai_caption": inputs["prompt"],
                                "viewpoint": "concat_view", "mode": "wam",
                                "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
                                "conditioning_fps": torch.tensor(25., dtype=torch.long), "action_fps": 25.},
                               "256", action_normalizer=self.normalizer)
        assert tuple(sample["video"].shape) == (3, 33, 320, 256) and tuple(sample["action"].shape) == (CHUNK, 64)
        assert torch.count_nonzero(sample["action"][..., DIM:]) == 0
        return sample


def collate(sample):
    """One sample as the native RoboLab server batches it (``_build_data_batch_from_sample``)."""
    import torch
    from cosmos_framework.data.generator.joint_dataloader import IterativeJointDataLoader

    return {k: [[v]] if k in IterativeJointDataLoader._MULTI_ITEM_KEYS else
            [v.unsqueeze(0)] if isinstance(v, torch.Tensor) else [v] for k, v in sample.items()}


def future_actions(generated, recipe):
    """The 32 future joint rows of a generated sample, denormalized once by native generation."""
    raw = generated["action"][0]
    if hasattr(raw, "detach"):
        raw = raw.detach().float().cpu().numpy()
    raw = np.asarray(raw, dtype=np.float32)
    rows = 33 if recipe == TWIN else CHUNK
    if raw.shape != (rows, DIM) or not np.isfinite(raw).all():
        raise RuntimeError(f"native generation returned {raw.shape}, expected ({rows}, 14)")
    return (raw[1:] if recipe == TWIN else raw).copy()


def inputs_for(spec):
    return (TwinInputs if spec["recipe"] == TWIN else DojoInputs)(spec["normalization"], spec["tokenizer"],
                                                                  spec["domain_id"])


def setup(spec, output_dir, dp_shard_size):
    from cosmos_framework.inference.args import OmniSetupOverrides
    from cosmos_framework.scripts.action_policy_server_utils import disable_runtime_ema_for_frozen_config

    built = OmniSetupOverrides(checkpoint_path=str(spec["checkpoint"]), config_file=str(spec["config"]),
                               output_dir=Path(output_dir), use_ema_weights=False, sampler="unipc", guardrails=False,
                               dp_shard_size=dp_shard_size, dp_replicate_size=1, cp_size=1, cfgp_size=1).build_setup()
    return disable_runtime_ema_for_frozen_config(built)


def generate(model, sample, seed):
    import torch

    with torch.inference_mode():
        return model.generate_samples_from_batch(collate(sample), seed=[int(seed)], **SAMPLER)


class LocalEngine:
    """The model on this process's one GPU, in its own one-rank process group."""

    def __init__(self, spec, output_dir):
        import torch

        if not torch.cuda.is_available():
            torch.cuda.init()  # says why: no GPU assigned, or a driver older than torch's CUDA
            raise RuntimeError("the Cosmos 3 policy requires its assigned GPU")
        from cosmos_framework.inference.common.init import init_script
        from cosmos_framework.inference.inference import OmniInference
        from cosmos_framework.scripts.action_policy_server_utils import maybe_init_distributed

        init_script()
        configure()
        maybe_init_distributed()
        self.spec = spec
        self.model = OmniInference.create(setup(spec, output_dir, 1)).model
        self.inputs = inputs_for(spec)

    def __call__(self, inputs, seed):
        return future_actions(generate(self.model, self.inputs(inputs), seed), self.spec["recipe"])

    def close(self):
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


class PairEngine:
    """A two-rank FSDP group (``world2``) on this session's two GPUs, fed one request at a time
    through a private queue."""

    def __init__(self, spec, output_dir, load_timeout=3540, request_timeout=1800):
        devices = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
        if len(devices) != 2 or len(set(devices)) != 2:
            raise RuntimeError(f"the two-rank Cosmos 3 policy needs exactly two GPUs, got {devices}")
        self.directory = Path(output_dir)
        self.queue = self.directory / "queue"
        self.queue.mkdir(parents=True)
        (self.queue / "spec.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                          for k, v in spec.items()}))
        self.sequence, self.request_timeout = 0, request_timeout
        env = {key: value for key, value in os.environ.items() if key not in _UNSET_DISTRIBUTED}
        self.log = (self.directory / "world2.log").open("wb")
        self.process = subprocess.Popen(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=2",
             "-m", f"{__package__}.world2", str(self.queue)],
            env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT)
        self._wait(lambda: all((self.queue / f"rank-{r}-loaded.json").exists() for r in range(2)), load_timeout)

    def _wait(self, ready, seconds):
        deadline = time.monotonic() + seconds
        while not ready():
            errors = sorted(self.queue.glob("ERROR-rank-*.json"))
            if errors:
                raise RuntimeError(f"two-rank Cosmos 3 policy failed: {errors[0].read_text()[-4000:]}")
            if self.process.poll() is not None:
                raise RuntimeError(f"two-rank Cosmos 3 policy exited {self.process.returncode}; "
                                   f"see {self.directory / 'world2.log'}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"two-rank Cosmos 3 policy timed out; see {self.directory / 'world2.log'}")
            time.sleep(.02)

    def __call__(self, inputs, seed):
        n, self.sequence = self.sequence, self.sequence + 1
        path = self.queue / f"request-{n:08d}.pkl"
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as stream:
            pickle.dump({"inputs": inputs, "seed": int(seed)}, stream, protocol=5)
        temporary.replace(path)
        response = self.queue / f"response-{n:08d}.npy"
        self._wait(response.exists, self.request_timeout)
        actions = np.load(response, allow_pickle=False)
        for item in (path, response):
            item.unlink(missing_ok=True)
        return actions

    def close(self):
        (self.queue / "STOP").touch(exist_ok=True)
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=30)
        finally:
            self.log.close()
