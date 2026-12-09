"""Adapter-owned Cosmos prompt-proxy seam around the pinned RLBench solver."""

from __future__ import annotations

import numpy as np


def prompt_proxy_controls(action_plans, text_plans):
    """Encode native interpolated [B,14,8] trajectories as old Cosmos control dicts."""
    if len(action_plans) != len(text_plans):
        raise ValueError("Cosmos Manip action and instruction batches must have equal length")
    controls = []
    for trajectory, plan in zip(action_plans, text_plans, strict=True):
        instruction = plan.get("language_plan", "") if isinstance(plan, dict) else str(plan or "")
        values = np.asarray(trajectory, dtype=np.float64)
        if values.shape != (14, 8) or not np.isfinite(values).all():
            raise ValueError(f"Cosmos Manip trajectory must be finite [14,8], got {values.shape}")
        controls.append({
            "instruction": str(instruction),
            "wiw_pose_targets": values.tolist(),
            "protocol": "PROMPT_CONDITIONED_PROXY",
        })
    return controls


def invoke_native_main(native_main, config_dir, argv):
    """Compose the pinned Hydra config by filesystem path, then call its native body.

    The fixed WiW tree's ``wiw_manip/configs`` has no ``__init__.py``. Hydra's
    module-relative ``config_path`` therefore fails in the deployed Hydra version;
    ``initialize_config_dir`` preserves those exact YAMLs without changing the source.
    """
    from pathlib import Path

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

    config_path = str(Path(config_dir).resolve())
    with initialize_config_dir(version_base=None, config_dir=config_path):
        config = compose(config_name=config_name, overrides=overrides)

    native_entry = getattr(native_main, "__wrapped__", None)
    if not callable(native_entry):
        raise RuntimeError("Expected the pinned Hydra-decorated wiw_manip.main function")
    return native_entry(config)


def cosmos_igenex_planner_class():
    """Reuse all official planner behavior except the missing historical Cosmos request shim."""
    from downstream.utils.worker_manager import check_inputdict, read_framed, write_framed
    from wiw_manip.planner.igenex_planner import IgenexPlanner

    class CosmosIgenexPlanner(IgenexPlanner):
        def set_world_model_type(self):
            super().set_world_model_type()
            if "_cosmos3_super_i2v" in str(getattr(self, "exp_id", "")):
                self.world_model_name = "cosmos3_super_i2v"

        def imagine_by_model_type(self, action_plans, text_plans, image, save_dirs):
            if self.world_model_type != "text" or self.world_model_name != "cosmos3_super_i2v":
                return super().imagine_by_model_type(action_plans, text_plans, image, save_dirs)
            controls = prompt_proxy_controls(action_plans, text_plans)
            input_dict = {
                "b_image": image.numpy(),
                "b_action": controls,
                "save_dirs": save_dirs,
                "return_objects": [True] * len(save_dirs),
                "request_model_name": self.world_model_name,
            }
            check_inputdict(input_dict)
            write_framed(self.igenex_sock, input_dict)
            return read_framed(self.igenex_sock)

    return CosmosIgenexPlanner


def main():
    # Patch only the planner class imported by the native Igenex evaluator. Its
    # episode loop, RLBenchEnv, action execution and native scoring remain untouched.
    import wiw_manip.evaluator.igenex_evaluator as evaluator
    from wiw_manip.planner import igenex_planner

    planner = cosmos_igenex_planner_class()
    igenex_planner.IgenexPlanner = planner
    evaluator.IgenexPlanner = planner
    import sys
    from pathlib import Path

    import wiw_manip.main as native_module

    config_dir = Path(native_module.__file__).resolve().parent / "configs"
    invoke_native_main(native_module.main, config_dir, sys.argv[1:])


if __name__ == "__main__":
    main()
