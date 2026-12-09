"""VPP2 RoboTwin bundles in the model's own session: upstream ``RoboDojoVPP2Policy``
(video-prediction-policy-2 @ ed398648) with a RoboTwin bundle's contract (14 joint positions,
history stride 15 at 15 Hz), stepped the way RoboTwin calls a policy.

A bundle is what ``vpp2_robotwin.cli export`` writes: ``action.pt`` (Action2B, proprio encoder
and the resolved training config), ``video.pt``, ``dataset_stats.json`` and ``manifest.json``.
Every observation enters the policy's history as upstream's ``observe`` records one per executed
action; when the pending actions run out the policy plans a 32-step chunk and executes its first
``replan`` steps.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

BUNDLE_FORMAT = "vpp2-robotwin-bundle-v1"
BUNDLE_FILES = ("action.pt", "video.pt", "dataset_stats.json", "manifest.json")


class ChunkStepper:
    """One action per call from chunks of ``infer()``: the first ``replan`` steps of each."""

    def __init__(self, infer, replan):
        self.infer, self.replan, self.pending = infer, int(replan), deque()

    def reset(self):
        self.pending.clear()

    def step(self):
        if not self.pending:
            chunk = np.asarray(self.infer(), dtype=np.float32)
            if chunk.ndim != 2 or len(chunk) < self.replan:
                raise ValueError(f"expected a chunk of at least {self.replan} actions, got {chunk.shape}")
            self.pending.extend(chunk[:self.replan])
        return self.pending.popleft()


def _policy_class():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from vpp2.checkpoint_compat import action_config
    from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from vpp2.policy import RoboDojoVPP2Policy, _model_dtype

    class RoboTwinVPP2Policy(RoboDojoVPP2Policy):
        """Upstream's policy construction with the RoboTwin contract checked instead of RoboDojo's;
        history, seeding, inference and denormalization are upstream's."""

        def __init__(self, bundle, wan_model_dir, *, device="cuda", mixed_precision="bf16",
                     num_inference_steps=10, sigma_shift=1.0, seed=1, replan_steps=24):
            bundle = Path(bundle).resolve()
            payload = torch.load(bundle / "action.pt", map_location="cpu", mmap=True, weights_only=True)
            cfg = OmegaConf.create(action_config(payload))
            data = cfg.data.train
            if (int(cfg.model.action_dit_config.hidden_dim), int(data.processor.action_output_dim),
                    int(data.processor.proprio_output_dim)) != (1024, 14, 14):
                raise ValueError("expected Action2B with RoboTwin's 14 joint positions")
            if list(data.video_size) != [240, 416] or data.video_resize_mode != "direct":
                raise ValueError("expected direct 240x416 T-shape preprocessing")
            if (data.condition_history_frames, data.condition_history_stride, data.action_horizon) != (8, 15, 32):
                raise ValueError("expected history8/stride15/horizon32")
            if not data.condition_include_episode_first or not data.condition_history_target_prefix:
                raise ValueError("episode anchor and history prefix are required")
            video_meta = torch.load(bundle / "video.pt", map_location="cpu", mmap=True, weights_only=True)
            if video_meta.get("step") != payload.get("step") or "dit" not in video_meta:
                raise ValueError("video/action step or format mismatch")
            del video_meta
            model_cfg = cfg.model
            model_cfg._target_ = "vpp2.runtime.create_vpp2_wan21_14b"
            model_cfg.model_id = str(Path(wan_model_dir).resolve())
            model_cfg.tokenizer_model_id = str(Path(model_cfg.model_id) / "google/umt5-xxl")
            model_cfg.dit_checkpoint_path = str(bundle / "video.pt")
            model_cfg.action_dit_pretrained_path = None
            model_cfg.load_text_encoder = True
            model_cfg.video_dit_config.use_gradient_checkpointing = False
            model_cfg.action_dit_config.use_gradient_checkpointing = False
            model = instantiate(model_cfg, model_dtype=_model_dtype(mixed_precision), device=device)
            model.action_expert.load_state_dict(payload["action_expert"], strict=True)
            model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            self.model = model.eval()
            self.processor = instantiate(data.processor).eval()
            self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(bundle / "dataset_stats.json")))
            self.action_dim = self.proprio_dim = self.output_action_dim = 14
            self.action_representation = "absolute_dual_arm_joint_position_plus_gripper"
            self.action_horizon = 32
            self.replan_steps, self.num_inference_steps = int(replan_steps), int(num_inference_steps)
            self.sigma_shift = float(sigma_shift)
            if not 1 <= self.replan_steps <= 32 or self.num_inference_steps < 1 or self.sigma_shift <= 0:
                raise ValueError("invalid inference horizon/steps/shift")
            self.base_seed, self.video_seed_offset = int(seed), 1000003
            self.text_cfg_scale, self.negative_prompt, self.rand_device, self.tiled = 1.0, "", "cpu", False
            self.video_size, self.visual_layout, self.per_camera_video_size = (240, 416), "robodojo_tshape", None
            self.num_video_frames, self.history_condition_frames = 17, 8
            self.history_stride = int(data.condition_history_stride)
            self.history_include_episode_first = True
            # Upstream keeps 7 strides plus two frames (177 at stride 25).
            self.history_buffer_size = 7 * self.history_stride + 2
            self.visual_planning_output_root, self.visual_planning_full_steps = None, 10
            self._history_by_env, self._history_anchor_by_env, self._history_step_by_env = {}, {}, {}
            self._latest_image_by_env, self._inference_index_by_env = {}, {}
            self._inference_index, self._request_context = 0, {}

    return RoboTwinVPP2Policy


def read_manifest(bundle):
    """The bundle's manifest, after checking it is a complete RoboTwin bundle."""
    bundle = Path(bundle)
    missing = [name for name in BUNDLE_FILES if not (bundle / name).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete VPP2 RoboTwin bundle {bundle}: missing {missing}")
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"expected a {BUNDLE_FORMAT} bundle, got {manifest.get('format')!r}")
    return manifest


class Policy:
    """A bundle answering one RoboTwin step at a time with its manifest's inference settings."""

    def __init__(self, bundle, wan):
        self.manifest = read_manifest(bundle)
        settings = self.manifest["inference"]
        self.inner = _policy_class()(bundle, wan, num_inference_steps=settings["steps"],
                                     sigma_shift=settings["shift"], seed=settings["seed"],
                                     replan_steps=settings["replan"])
        self.stepper = ChunkStepper(self._plan, settings["replan"])
        self._observation = self._instruction = None

    def reset(self):
        self.inner.reset()
        self.stepper.reset()

    def _plan(self):
        return self.inner._infer_action_chunk(self._observation, self._instruction)

    def action(self, head, left_wrist, right_wrist, state, instruction):
        self._observation = {"observation": {"head_camera": {"rgb": head}, "left_camera": {"rgb": left_wrist},
                                             "right_camera": {"rgb": right_wrist}},
                             "joint_action": {"vector": np.asarray(state, dtype=np.float32)}, "env_idx": 0}
        self._instruction = instruction
        self.inner.observe(self._observation)
        return self.stepper.step()
