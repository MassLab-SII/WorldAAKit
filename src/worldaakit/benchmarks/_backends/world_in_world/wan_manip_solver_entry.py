"""Adapter-owned Wan prompt-proxy seam around the pinned RLBench solver."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


# request_model_name this adapter sends to the bridge for the model it fronts.
# Matrix Manipulation reuses this same prompt-proxy seam, so the name is per-job.
WORLD_MODEL_NAME = os.environ.get("WIW_WORLD_MODEL_NAME", "wan22_i2v_a14b")


def prompt_proxy_controls(action_plans, text_plans):
    """Serialize the native 14x8 candidate plan without claiming action conditioning."""
    if len(action_plans) != len(text_plans):
        raise ValueError("Wan Manip action and instruction batches must have equal length")
    controls = []
    for trajectory, plan in zip(action_plans, text_plans):
        instruction = plan.get("language_plan", "") if isinstance(plan, dict) else str(plan or "")
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("Wan Manip prompt-proxy control requires a non-empty language plan")
        values = np.asarray(trajectory, dtype=np.float64)
        if values.shape != (14, 8) or not np.isfinite(values).all():
            raise ValueError("Wan Manip trajectory must be finite [14,8], got {}".format(values.shape))
        controls.append({
            "instruction": instruction,
            "wiw_pose_targets": values.tolist(),
            "protocol": "PROMPT_CONDITIONED_PROXY",
        })
    return controls


def wan_igenex_planner_class():
    """Keep the pinned planner and redirect only the historical Wan proxy request."""
    from downstream.utils.worker_manager import check_inputdict, read_framed, write_framed
    from wiw_manip.planner.igenex_planner import IgenexPlanner

    class WanIgenexPlanner(IgenexPlanner):
        # The pinned planner stores no model name; the adapter owns it here so the route
        # does not depend on an attribute only the unit fixture used to set.
        world_model_name = WORLD_MODEL_NAME

        def imagine_by_model_type(self, action_plans, text_plans, image, save_dirs):
            if (self.world_model_type not in ("text", "camera")
                    or self.world_model_name != WORLD_MODEL_NAME):
                return super().imagine_by_model_type(action_plans, text_plans, image, save_dirs)

            controls = prompt_proxy_controls(action_plans, text_plans)
            directories = [str(value) for value in save_dirs]
            if len(controls) != len(directories):
                raise ValueError("Wan Manip proxy and save-directory batches must have equal length")
            prediction_context = []
            for control, directory in zip(controls, directories):
                prediction_context.append({
                    "task": "manip",
                    "candidate_id": directory,
                    "task_instruction": control["instruction"],
                    "candidate_trajectory": control["wiw_pose_targets"],
                    "embodiment_id": "franka_panda_parallel_gripper",
                })

            payload = {
                "b_image": image.numpy(),
                "b_action": controls,
                "save_dirs": directories,
                "return_objects": [True] * len(directories),
                "request_model_name": self.world_model_name,
                "prediction_context": prediction_context,
            }
            check_inputdict(payload)
            write_framed(self.igenex_sock, payload)
            return read_framed(self.igenex_sock)

    return WanIgenexPlanner


def invoke_native_main(native_main, config_dir, argv):
    """Compose the pinned Hydra YAML by path and invoke its original main body."""
    from hydra import compose, initialize_config_dir

    arguments = list(argv)
    config_name = "config"
    overrides = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--config-name":
            index += 1
            if index >= len(arguments):
                raise ValueError("--config-name requires a value")
            config_name = arguments[index]
        elif argument.startswith("--config-name="):
            config_name = argument.split("=", 1)[1]
        else:
            overrides.append(argument)
        index += 1

    with initialize_config_dir(version_base=None, config_dir=str(Path(config_dir).resolve())):
        config = compose(config_name=config_name, overrides=overrides)
    native_entry = getattr(native_main, "__wrapped__", None)
    if not callable(native_entry):
        raise RuntimeError("Expected the pinned Hydra-decorated wiw_manip.main function")
    return native_entry(config)


def main():
    # Replace only the planner class consumed by the pinned evaluator. The RLBench
    # episode loop, environment, action execution and native scoring remain untouched.
    import wiw_manip.evaluator.igenex_evaluator as evaluator
    from wiw_manip.planner import igenex_planner

    planner = wan_igenex_planner_class()
    igenex_planner.IgenexPlanner = planner
    evaluator.IgenexPlanner = planner

    import wiw_manip.main as native_module

    config_dir = Path(native_module.__file__).resolve().parent / "configs"
    return invoke_native_main(native_module.main, config_dir, sys.argv[1:])


if __name__ == "__main__":
    main()
