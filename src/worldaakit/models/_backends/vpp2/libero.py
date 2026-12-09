"""The released VPP2 LIBERO policy in the model's own session (video-prediction-policy-2 @ ed398648).

Construction and one replan follow upstream's standard-LIBERO evaluation
(``vpp2.libero.evaluate.worker_config`` and ``eval_libero_single._predict_action_chunk``): the
four-suite Video-10k + Action-30k pair, tokenizer length 128, both cameras resized directly to
224x224 and concatenated horizontally (``training_exact``), the 8-D proprio (end-effector
position, axis-angle and finger joints), 10 Euler steps with shift 5, seed 42 and video seed 43
on every replan, min/max denormalization and a binarized gripper. The first ``replan`` (10)
actions of each 32-step chunk are executed, as LIBERO's native OSC commands. Upstream's simulator helpers import LIBERO; this
session has no simulator, so the few pure functions it needs are reproduced here.
"""
import inspect
import math
from pathlib import Path

import numpy as np

from .robotwin import ChunkStepper

VIDEO, ACTION, STATS = "video_step010000.pt", "action_step030000.pt", "dataset_stats.json"
SETTINGS = {"seed": 42, "video_seed_offset": 1, "steps": 10, "shift": 5.0, "horizon": 32, "replan": 10}


def quat2axisangle(quat):
    """robosuite's ``quat2axisangle`` (xyzw), as upstream's ``libero_utils`` copies it."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / den


class Policy:
    """The released pair answering one LIBERO step per call."""

    def __init__(self, checkpoint, wan, training_config, device="cuda"):
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from vpp2.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from vpp2.libero.eval_helpers import compose_libero_camera_views
        from vpp2.utils.pytorch_utils import set_global_seed

        checkpoint, wan = Path(checkpoint).resolve(), Path(wan).resolve()
        cfg = OmegaConf.load(training_config)
        model_cfg = cfg.model
        model_cfg.model_id = str(wan)
        model_cfg.tokenizer_model_id = str(wan / "google/umt5-xxl")
        model_cfg.dit_checkpoint_path = str(checkpoint / VIDEO)
        model_cfg.load_text_encoder = True
        model_cfg.tokenizer_max_len = 128
        model_cfg.skip_dit_load_from_pretrain = True
        model_cfg.action_dit_pretrained_path = None
        if (int(model_cfg.proprio_dim), int(model_cfg.action_dit_config.action_dim)) != (8, 7):
            raise ValueError("expected the LIBERO Action expert (8-D proprio, 7-D actions)")
        set_global_seed(SETTINGS["seed"], get_worker_init_fn=False)
        precision = str(cfg.get("mixed_precision", "bf16"))
        dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        model = instantiate(model_cfg, model_dtype=dtype, device=device)
        model.load_checkpoint(str(checkpoint / ACTION), video_checkpoint_override=str(checkpoint / VIDEO))
        self.model = model.to(device).eval()
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(checkpoint / STATS)))
        self.cfg, self.device, self.prompt_template = cfg, device, DEFAULT_PROMPT
        self.compose = compose_libero_camera_views
        self.video_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
        self.height, self.width = (int(value) for value in cfg.data.train.video_size)
        signature = inspect.signature(self.model.infer_action).parameters
        self.extra = {**({"video_seed": SETTINGS["seed"] + SETTINGS["video_seed_offset"]} if "video_seed" in signature else {}),
                      **({"num_video_frames": self.video_frames} if "num_video_frames" in signature else {})}
        self.stepper = ChunkStepper(self._plan, SETTINGS["replan"])
        self._inputs = None

    def reset(self):
        self.stepper.reset()

    def _plan(self):
        import torch

        image, wrist, state, task = self._inputs
        processor = self.processor
        rgb = self.compose({"image": image, "wrist_image": wrist},
                           concatenation=str(self.cfg.data.train.get("concat_multi_camera", "horizontal")),
                           image_shapes=[meta["shape"] for meta in processor.shape_meta["images"]],
                           num_cameras=int(processor.num_output_cameras), preprocess_mode="training_exact")
        if tuple(rgb.shape[:2]) != (self.height, self.width):
            raise ValueError(f"camera canvas {rgb.shape[:2]} differs from {(self.height, self.width)}")
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=self.model.torch_dtype)
        x = x * (2.0 / 255.0) - 1.0
        (state_meta,) = processor.shape_meta["state"]
        batch = {"state": {state_meta["key"]: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        proprio = processor.normalizer.forward(processor.action_state_transform(batch))["state"][state_meta["key"]]
        with torch.no_grad():
            pred = self.model.infer_action(
                prompt=self.prompt_template.format(task=task), input_image=x, action_horizon=SETTINGS["horizon"],
                negative_prompt="", text_cfg_scale=1.0, num_inference_steps=SETTINGS["steps"], proprio=proprio,
                sigma_shift=SETTINGS["shift"], seed=SETTINGS["seed"], rand_device="cpu", tiled=False, **self.extra)
        action = pred["action"]
        action = action.unsqueeze(0) if action.ndim == 2 else action
        (action_meta,) = processor.shape_meta["action"]
        normalizer = processor.normalizer.normalizers["action"][action_meta["key"]]
        chunk = normalizer.backward(action.to(dtype=torch.float32, device="cpu")).numpy()[0]
        # Upstream maps the [0, 1] gripper to [-1, 1] (+1 opens), binarizes it and flips its sign
        # for LIBERO's controller (+1 closes): the native 7-D OSC command.
        chunk[..., -1] = -np.sign(chunk[..., -1] * 2 - 1)
        return chunk

    def action(self, image, wrist, eef_pos, eef_quat, gripper_qpos, task):
        state = np.concatenate((eef_pos, quat2axisangle(eef_quat), gripper_qpos)).astype(np.float32)
        self._inputs = (image, wrist, state, task)
        return self.stepper.step()
