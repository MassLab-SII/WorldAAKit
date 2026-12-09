"""World-in-World Active Embodied Question Answering on HM3D."""
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO

from ._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge
from ._backends.world_in_world.matrix_protocol import SOLVER_CAMERA_INPUTS, _MatrixWorldInWorld
from ._backends.world_in_world.wan_bridge import WanWorldModelBridge
from ._backends.world_in_world import AEQA_CONTEXT_ENTRY, WAN_SOLVER_ENTRY
from ._backends.world_in_world.solver import VLM, _WorldInWorld


EVALUATOR_SERVICES = ("openai", "vllm", "sglang")


class WorldInWorldAEQA(_WorldInWorld):
    """Active Embodied QA on HM3D (OpenEQA questions): explore, then answer; scored by an LLM judge."""

    id = "world-in-world-aeqa"
    options = {
        'grounding_sam2_host': Option(scope='runtime'),
        'evaluator_host': Option(scope='runtime'),
        'evaluator_api_key_env': Option(scope='runtime'),
        'eval_model': Option(scope='evaluate'),
        'evaluator_model': Option(scope='evaluate'),
        'evaluator_service': Option(scope='evaluate'),
    }
    name = "World-in-World Active Embodied QA"
    task = "AEQA"
    official_episodes = 184
    metric_keys = ("total_size", "valid_size", "valid_score", "mean_score", "mean_traj_len", "mean_efficiency")
    data_paths = ("WIW_datasets/eval_datasets/AEQA/episodes_AEQA.json.gz", "scene_datasets/hm3d")
    massworld_entry = "World-in-World"
    tags = ("world-in-world", "closed-loop", "T3", "embodied-qa")

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("evaluator_service", "openai") not in EVALUATOR_SERVICES:
            raise ValueError(f"{self.id}: evaluator_service must be one of {EVALUATOR_SERVICES}")

    def instruments(self):
        return {**super().instruments(), "eval_model": str(self.options.get("eval_model", VLM))}

    def task_arguments(self):
        return ["--eval_model", self.instruments()["eval_model"],
                "--grounding_sam2_host", self.host("grounding_sam2_host"), "--defer_official_eval"]

    def evaluator_identity(self):
        return {"evaluator": "downstream/evaluator.py (OpenEQA LLM match)",
                "evaluator_model": str(self.options.get("evaluator_model", "gpt-4o")),
                "evaluator_service": str(self.options.get("evaluator_service", "openai"))}

    def evaluator_command(self, exp_id):
        identity = self.evaluator_identity()
        argv = super().evaluator_command(exp_id) + [
            "--service", identity["evaluator_service"], "--model", identity["evaluator_model"],
            "--api-key-env", str(self.options.get("evaluator_api_key_env", "OPENAI_API_KEY"))]
        if identity["evaluator_service"] != "openai":
            argv += ["--host", self.host("evaluator_host")]
        return argv


class WanWorldInWorldAEQA(WorldInWorldAEQA):
    id = "wan-world-in-world-aeqa"
    bridge_type = WanWorldModelBridge

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("workers", 1) != 1:
            raise ValueError("Wan A-EQA context forwarding requires one solver worker")

    @property
    def solver_name(self):
        return "wan_solver_entry.py -> downstream.solver_AEQA"

    def solver_command(self, case, exp_id, workspace, world_model):
        argv = super().solver_command(case, exp_id, workspace, world_model)
        return ["-u", str(WAN_SOLVER_ENTRY), *argv[3:]]


class CosmosWorldInWorldAEQA(WorldInWorldAEQA):
    id = "cosmos-world-in-world-aeqa"
    bridge_type = CosmosWorldModelBridge

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("workers", 1) != 1:
            raise ValueError("Cosmos A-EQA context forwarding requires one solver worker")

    @property
    def solver_name(self):
        return "aeqa_context_solver_entry.py -> downstream.solver_AEQA"

    def solver_command(self, case, exp_id, workspace, world_model):
        argv = super().solver_command(case, exp_id, workspace, world_model)
        return ["-u", str(AEQA_CONTEXT_ENTRY), *argv[3:]]


class MatrixWorldInWorldAEQA(_MatrixWorldInWorld, WorldInWorldAEQA):
    id = "matrix-world-in-world-aeqa"
    name = "World-in-World A-EQA with Matrix 3.5 camera condition"
    protocol = CAMERA_TO_VIDEO
    inputs = SOLVER_CAMERA_INPUTS
