"""The released InternW0-Delta RoboTwin policy, as its official policy server runs it.

The runtime and session settings come from the official
``eval.robotwin.policy.build_robotwin_runtime_and_session_config`` with
``configs/sim_robotwin.yaml`` exactly as ``eval/robotwin/server.py`` passes them (horizon 32,
replan 10, 10 inference steps, seed 0, bf16, ``assets/stats/robotwin.json``). The official client
asks ``get_action`` for a chunk of ``replan`` absolute joint targets and acknowledges every
executed one with ``update_obs`` and the observation after it; here each call carries that
observation, so the acknowledgement happens on the next call.
"""
import sys
from collections import deque

import numpy as np

from . import compose, prepare_environment


class Policy:
    def __init__(self, source, checkpoint, models, vlm, work_dir):
        source = prepare_environment(source, models, vlm, work_dir)
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from eval.robotwin import policy as deploy_policy
        from omegaconf import OmegaConf

        cfg = compose(source, "sim_robotwin.yaml", ["task=robotwin"])
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.action_dit_pretrained_path = None
        cfg.model.understanding.vlm_model_path = str(vlm)
        runtime, config = deploy_policy.build_robotwin_runtime_and_session_config({
            "resolved_config": cfg, "sim_task": "robotwin", "ckpt_setting": str(checkpoint),
            "dataset_stats_path": str(source / "assets/stats/robotwin.json"),
            "action_horizon": 32, "action_hz": float(cfg.EVALUATION.action_hz), "replan_steps": 10,
            "num_inference_steps": 10, "seed": int(cfg.seed), "device": "cuda:0", "mixed_precision": "bf16",
            "model_overrides": OmegaConf.to_container(cfg.model, resolve=True)})
        self.session = deploy_policy.RobotWinPolicySession(runtime=runtime, config=config)
        self.settings = {"action_horizon": config.action_horizon, "replan_steps": config.replan_steps,
                         "num_inference_steps": config.num_inference_steps, "seed": config.seed,
                         "action_hz": config.action_hz, "video_size": list(config.video_size)}
        self.queue = deque()

    def reset(self):
        self.session.reset()
        self.queue.clear()

    def action(self, head, left_wrist, right_wrist, state, instruction):
        observation = {"observation": {"head_camera": {"rgb": head}, "left_camera": {"rgb": left_wrist},
                                       "right_camera": {"rgb": right_wrist}},
                       "joint_action": {"vector": np.asarray(state, dtype=np.float32)}}
        if self.session.pending_model_actions:  # the observation after the previous action
            self.session.update_obs(observation)
        if not self.queue:
            self.queue.extend(self.session.get_action({"observation": observation, "instruction": instruction}))
        return np.asarray(self.queue.popleft(), dtype=np.float32)
