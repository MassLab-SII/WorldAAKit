"""World-in-World Active Recognition on MP3D."""
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO

from ._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge
from ._backends.world_in_world.matrix_protocol import SOLVER_CAMERA_INPUTS, _MatrixWorldInWorld
from ._backends.world_in_world.wan_bridge import WanWorldModelBridge
from ._backends.world_in_world.solver import _WorldInWorld


class WorldInWorldAR(_WorldInWorld):
    """Active Recognition on MP3D: identify the target object by moving to see it better."""

    id = "world-in-world-ar"
    options = {'sam2_host': Option(scope='runtime')}
    name = "World-in-World Active Recognition"
    task = "AR"
    official_episodes = 551
    metric_keys = ("total_size", "correct", "accuracy", "mean_traj_len")
    data_paths = ("WIW_datasets/eval_datasets/AR", "scene_datasets/mp3d")
    massworld_entry = "World-in-World"
    tags = ("world-in-world", "closed-loop", "T3", "active-recognition")

    def task_arguments(self):
        return ["--sam2_host", self.host("sam2_host")]


class WanWorldInWorldAR(WorldInWorldAR):
    id = "wan-world-in-world-ar"
    bridge_type = WanWorldModelBridge


class CosmosWorldInWorldAR(WorldInWorldAR):
    id = "cosmos-world-in-world-ar"
    bridge_type = CosmosWorldModelBridge


class MatrixWorldInWorldAR(_MatrixWorldInWorld, WorldInWorldAR):
    id = "matrix-world-in-world-ar"
    name = "World-in-World AR with Matrix 3.5 camera condition"
    protocol = CAMERA_TO_VIDEO
    inputs = SOLVER_CAMERA_INPUTS
