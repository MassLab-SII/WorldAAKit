"""The released InternW0-Delta LIBERO policy, as its official online evaluation runs it.

The model, processor and initial CPU sampling state come from the official
``eval.libero_plus.server._build_runtime`` with ``configs/sim_libero_plus.yaml`` (seed 42, horizon
32, replan 10, 10 inference steps, binarized gripper, ``assets/stats/libero.json``); each episode
is a fresh ``OnlinePolicySession`` starting from that sampling state, driven the way the official
client drives it: ``act`` on every control step and ``observe`` with the observation after each
executed action. Its memory video and proprio history therefore see every step.
"""
import sys

import numpy as np

from . import compose, prepare_environment


class Policy:
    def __init__(self, source, checkpoint, models, vlm, work_dir):
        source = prepare_environment(source, models, vlm, work_dir)
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from eval.libero_plus.server import _build_runtime
        from eval.profiler import Profiler

        cfg = compose(source, "sim_libero_plus.yaml", [
            f"ckpt={checkpoint}", f"EVALUATION.dataset_stats_path={source / 'assets/stats/libero.json'}",
            f"EVALUATION.output_dir={work_dir}/internw0-delta-libero"])
        self.runtime = _build_runtime(cfg, Profiler(enabled=False))
        self.settings = {key: cfg.EVALUATION[key] for key in ("replan_steps", "action_horizon", "binarize_gripper")}
        self.settings.update(seed=int(cfg.seed), num_inference_steps=int(cfg.EVALUATION.num_inference_steps))
        self.session, self.timestep, self.acted = None, 0, False

    def reset(self):
        if self.session is not None:
            self.session.close()
        self.session, self.timestep, self.acted = None, 0, False

    def _start(self, task):
        from eval.libero_plus.online_policy import OnlinePolicySession
        from omegaconf import OmegaConf

        runtime = self.runtime
        self.session = OnlinePolicySession(
            model=runtime.model, processor=runtime.processor,
            cfg=OmegaConf.create(OmegaConf.to_container(runtime.cfg, resolve=False)),
            action_horizon=runtime.action_horizon, input_w=runtime.input_w, input_h=runtime.input_h,
            model_device=runtime.model_device, torch_rng_state=runtime.initial_cpu_rng_state)
        self.session.reset(task_suite_name="", task_id=-1, task_description=task)

    def action(self, image, wrist, eef_pos, eef_quat, gripper_qpos, joint_pos, task):
        # The official helpers rotate LIBERO's raw renders by 180 degrees; the benchmark already did.
        obs = {"agentview_image": np.ascontiguousarray(image[::-1, ::-1]),
               "robot0_eye_in_hand_image": np.ascontiguousarray(wrist[::-1, ::-1]),
               "robot0_eef_pos": np.asarray(eef_pos, dtype=np.float64),
               "robot0_eef_quat": np.asarray(eef_quat, dtype=np.float64),
               "robot0_gripper_qpos": np.asarray(gripper_qpos, dtype=np.float64),
               "robot0_joint_pos": np.asarray(joint_pos, dtype=np.float64)}
        if self.session is None:
            self._start(task)
        elif self.acted:  # the observation after the previous action
            self.session.observe(obs, done=False)
        answer = self.session.act(obs, timestep=self.timestep)
        self.timestep, self.acted = self.timestep + 1, True
        return np.asarray(answer["action"], dtype=np.float64)  # LIBERO's OSC command: +1 closes
