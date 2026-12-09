"""Benchmark-owned prompt control for the historically evaluated Wan TI2V-5B path."""

from pathlib import Path

from .bridge import WorldModelBridge

ACTION_LABELS = {0: "placeholder", 1: "forward 0.2m", 2: "turn left 22.5 degrees",
                 3: "turn right 22.5 degrees", 4: "stop"}


def historical_wan_prompt(actions, save_dir, *, task, context=None):
    """Match the repro's ``downstream/wan_prompt_control.py`` prompt construction."""
    if task == "Manipulation":
        import numpy as np

        if not isinstance(actions, dict) or actions.get("protocol") != "PROMPT_CONDITIONED_PROXY":
            raise ValueError("Wan Manipulation requires a PROMPT_CONDITIONED_PROXY action record")
        instruction = str(actions.get("instruction", "")).strip()
        if not instruction:
            raise ValueError("Wan Manipulation proxy requires a non-empty language plan")
        context = context if isinstance(context, dict) else {}
        trajectory = context.get("candidate_trajectory", actions.get("wiw_pose_targets"))
        if trajectory is None:
            raise ValueError("Wan Manipulation proxy requires candidate trajectory provenance")
        values = np.asarray(trajectory, dtype=np.float64)
        if values.shape != (14, 8) or not np.isfinite(values).all():
            raise ValueError(f"Wan Manipulation trajectory must be finite [14,8], got {values.shape}")
        return (
            "Predict a plausible future visual sequence from the current robot-camera observation "
            "that illustrates this high-level manipulation plan: " + instruction +
            ". Preserve the objects, scene, and robot embodiment. This is a text-conditioned "
            "proxy prediction, not an exact trajectory-conditioned simulation."
        )
    ids = [int(value) for value in actions]
    if ids and ids[0] == 0:
        ids = ids[1:]
    labels = [ACTION_LABELS[value] for value in ids]
    motion = ", then ".join(labels)
    if task == "AEQA":
        if not context or context.get("task") != "aeqa" or not context.get("question"):
            raise ValueError("Wan A-EQA requires the original solver's question context; refusing a generic prompt")
        return (f"Question to answer through embodied exploration: {context['question']} "
                "Predict future first-person views for this exact candidate camera-motion sequence: "
                f"{motion}. Preserve scene identity and geometry; do not answer the question in the generated video.")
    if task not in {"AR", "IGNav"}:
        raise ValueError(f"unsupported historical Wan task: {task}")
    goal = any((directory / "goal_image.png").is_file()
               for directory in (Path(save_dir), *Path(save_dir).parents))
    prefix = ("Navigate toward the target represented by the episode goal image. "
              "Follow this exact candidate camera-motion sequence: " if goal else
              "Follow this exact sequence of camera motions: ")
    return ("Static first-person camera in an indoor environment. " + prefix + motion +
            ". Preserve scene identity and geometry while predicting the resulting future views.")


class WanWorldModelBridge(WorldModelBridge):
    def prompt_for(self, actions, save_dir, request, index):
        contexts = request.get("prediction_context")
        if contexts is not None:
            if not isinstance(contexts, (list, tuple)) or len(contexts) != len(request["save_dirs"]):
                raise ValueError("Wan prediction_context must match the candidate batch")
            context = contexts[index]
        else:
            context = None
        return historical_wan_prompt(actions, save_dir, task=self.case.metadata["task"], context=context)
