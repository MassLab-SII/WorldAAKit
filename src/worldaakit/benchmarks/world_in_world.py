"""World-in-World navigation and manipulation entries."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import ClassVar

from worldaakit.contracts import EvaluationResult
from worldaakit.io import write_json
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO
from worldaakit.sources import link_asset

from ._backends.world_in_world import COSMOS_MANIP_SOLVER_ENTRY, WAN_MANIP_SOLVER_ENTRY, results
from ._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge
from ._backends.world_in_world.matrix_manip_bridge import MatrixManipulationWorldModelBridge
from ._backends.world_in_world.matrix_protocol import SOLVER_CAMERA_INPUTS, _MatrixWorldInWorld
from ._backends.world_in_world.solver import (
    GENERATION, PIN, SOURCE, UNUSED_SOURCE, VLM, WORLD_MODEL_NAME as WORLD_MODEL_NAME, _WorldInWorld, positive_int as positive_int,
)
from ._backends.world_in_world.wan_bridge import WanWorldModelBridge


MANIPULATION_TASKS = ("slide_block_to_color_target", "push_buttons", "insert_onto_square_peg", "stack_cups")


class WorldInWorldIGNav(_WorldInWorld):
    """Image-Goal Navigation on HM3D: reach the viewpoint shown in the goal image."""

    id = "world-in-world-ignav"
    name = "World-in-World Image-Goal Navigation"
    task = "IGNav"
    official_episodes = 144  # released episodes_IGNav.json.gz: num_items == len(data) == 144
    metric_keys = ("total_size", "sr", "spl", "mean_traj_len")
    data_paths = ("WIW_datasets/eval_datasets/IGNav/igdataset_goal_imgs.zip",
                  "WIW_datasets/eval_datasets/IGNav/episodes_IGNav.json.gz", "scene_datasets/hm3d/val")
    massworld_entry = "World-in-World"
    tags = ("world-in-world", "closed-loop", "T3", "navigation")

    def materialize(self, context):
        # The pinned loader expands goal_imgs_unzipped beside its zip on first use.
        # Keep that directory in the private run view, not under the user's data root.
        workspace = self.source_view(SOURCE["id"], context.work_dir / "backend" / SOURCE["id"],
                                     exclude=self.excluded_source)
        data = self.path("data")
        for name in self.data_paths[:2]:
            link_asset(workspace / "data" / name, data / name)
        link_asset(workspace / "data" / "scene_datasets" / "hm3d", data / "scene_datasets" / "hm3d")
        return workspace


class WanWorldInWorldIGNav(WorldInWorldIGNav):
    id = "wan-world-in-world-ignav"
    bridge_type = WanWorldModelBridge


class CosmosWorldInWorldIGNav(WorldInWorldIGNav):
    id = "cosmos-world-in-world-ignav"
    bridge_type = CosmosWorldModelBridge


class WorldInWorldManipulation(_WorldInWorld):
    """RLBench manipulation through ``wiw_manip``: the VLM planner ranks candidate plans by the
    world model's imagined outcomes (``vlm-igenex``, text-conditioned)."""

    id = "world-in-world-manipulation"
    name = "World-in-World Robotic Manipulation"
    task = "Manipulation"
    task_type = "manipulation"
    official_episodes = 200
    metric_keys = ("total_num_tasks", "num_success", "success_rate", "avg_planner_steps")
    runtime = replace(_WorldInWorld.runtime, environment="worldaakit-world-in-world-manip",
                      imports=("hydra", "omegaconf", "pyrep", "amsolver", "gymnasium", "torch",
                               "cv2", "numpy", "openai", "PIL"))
    options = {
        'data': Option(path=True, scope='evaluate'),
        'manip_data': Option(path=True, scope='runtime'),
        'eval_sets': Option(),
        'selected_episodes': Option(scope='evaluate'),
        'solver_env': Option(),
        'manip_backend': Option(),
        'planner_model': Option(str, default=VLM, description="VLM planner used during the manipulation rollout"),
        'simulator_root': Option(path=True, scope='runtime'),
        'wm_condition_mode': Option(scope='evaluate'),
    }
    excluded_source = UNUSED_SOURCE + ("downstream/world-in-world-manip/data",)
    reserved_solver_args = frozenset({"env", "exp_name", "model_name", "model_type", "igenex_host",
                                      "eval_sets", "wm_condition_mode"})
    massworld_entry = "World-in-World"
    tags = ("world-in-world", "closed-loop", "T3", "manipulation")

    def __init__(self, options=None):
        super().__init__(options)
        sets = self.options.get("eval_sets")
        if not self.option("planner_model").strip():
            raise ValueError(f"{self.id}: planner_model must be a non-empty model name")
        if not isinstance(sets, (list, tuple)) or not sets or len(set(sets)) != len(sets):
            raise ValueError(f"{self.id} requires eval_sets: the RLBench tasks to run, e.g. {list(MANIPULATION_TASKS)}")
        unknown_sets = set(sets) - set(MANIPULATION_TASKS)
        if unknown_sets:
            raise ValueError(f"{self.id}: unsupported RLBench task names: {sorted(unknown_sets)}")
        if not str(self.options.get("solver_env", "vlm-igenex")).endswith("-igenex"):
            raise ValueError(f"{self.id}: solver_env must be an *-igenex configuration; only those query the world model")
        if self.options.get("wm_condition_mode", "zero_shot_text") != "zero_shot_text":
            raise ValueError(f"{self.id}: the served world model is text-conditioned (wm_condition_mode=zero_shot_text)")
        selected = self.options.get("selected_episodes")
        if selected is not None:
            if not isinstance(selected, dict) or not selected:
                raise ValueError(f"{self.id}: selected_episodes must map RLBench task names to non-empty pair lists")
            unknown = set(selected) - set(sets)
            if unknown:
                raise ValueError(f"{self.id}: selected_episodes names tasks outside eval_sets: {sorted(unknown)}")
            missing = set(sets) - set(selected)
            if missing:
                raise ValueError(f"{self.id}: selected_episodes must bound every eval_set: {sorted(missing)}")
            for task_name, pairs in selected.items():
                if not isinstance(pairs, (list, tuple)) or not pairs:
                    raise ValueError(f"{self.id}: selected_episodes[{task_name!r}] must not be empty")
                normalized = []
                for pair in pairs:
                    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                            or any(type(value) is not int or value < 0 for value in pair)):
                        raise ValueError(f"{self.id}: episode pairs must be non-negative [variation, episode] integers")
                    normalized.append(tuple(pair))
                if len(set(normalized)) != len(normalized):
                    raise ValueError(f"{self.id}: selected_episodes[{task_name!r}] contains duplicate pairs")

    @classmethod
    def test_options(cls, options, *, sample_limit=8):
        # Episodes are fixed per task by the official configuration.
        return super().test_options(options, sample_limit=None)

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        # PyRep is vendored by the pinned official source, but historical Conda
        # environments may contain an editable install whose source path has moved.
        # Declare the pinned copy for both doctor/setup import checks and solver runs.
        envs = "{source:world-in-world}/downstream/world-in-world-manip/wiw_manip/envs"
        python_paths = (*runtime.python_paths, envs, f"{envs}/PyRep")
        runtime = replace(runtime, python_paths=python_paths,
                          variables={**runtime.variables, **self.simulator_environment()})
        if not self.options.get("manip_data"):
            return runtime
        selected = self.options.get("selected_episodes")
        assets = []
        for task in self.options["eval_sets"]:
            pairs = (selected or {}).get(task)
            if pairs:
                assets.extend(f"{{manip_data}}/{task}/variation{variation}/episodes/episode{episode}"
                              for variation, episode in pairs)
            else:
                assets.append(f"{{manip_data}}/{task}")
        return replace(runtime, assets=(*runtime.assets, *assets))

    def simulator_environment(self):
        """Expose the selected CoppeliaSim libraries to PyRep's import and runtime."""
        if not self.options.get("simulator_root"):
            return {}
        paths = [str(self.path("simulator_root"))]
        inherited = os.environ.get("LD_LIBRARY_PATH", "")
        if inherited and inherited not in paths:
            paths.append(inherited)
        return {"LD_LIBRARY_PATH": os.pathsep.join(paths)}

    def materialize(self, context):
        workspace = super().materialize(context)
        if not self.options.get("manip_data"):
            raise ValueError(f"{self.id} requires manip_data, the external RLBench task-data root")
        data_dir = self.manip_root(workspace) / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for task in self.options["eval_sets"]:
            link_asset(data_dir / task, self.path("manip_data") / task)
        return workspace

    def cases(self, context):
        del context
        sets = [str(item) for item in self.options["eval_sets"]]
        selected = self.options.get("selected_episodes")
        subset_count = sum(len(pairs) for pairs in selected.values()) if selected else None
        suffix = f"-subset{subset_count}" if subset_count is not None else ""
        yield self.case("manipulation-" + "+".join(sets) + suffix, inputs={}, parameters=dict(GENERATION),
                        metadata={"task": self.task, "eval_sets": sets, "episode_index_first": 0,
                                  "episode_index_last": None, "official_episodes": self.official_episodes,
                                  "planner_model": self.instruments()["planner_model"],
                                  "solver_env": str(self.options.get("solver_env", "vlm-igenex")),
                                  "selected_episodes": selected})

    def validate_prediction(self, bundle):
        super().validate_prediction(bundle)
        recorded = bundle.provenance.get("instruments", {}).get("planner_model")
        if recorded != self.instruments()["planner_model"]:
            raise ValueError(f"{self.id}: rollout planner_model differs from the configured planner")

    @staticmethod
    def selected_episodes_override(selected):
        """Hydra override consumed by the pinned RLBenchEnv selected-pair filter."""
        if not selected:
            return None
        tasks = []
        for task, pairs in selected.items():
            values = ",".join(f"[{variation},{episode}]" for variation, episode in pairs)
            tasks.append(f"{task}:[{values}]")
        return "+selected_episodes={" + ",".join(tasks) + "}"

    def instruments(self):
        return {"planner_model": self.option("planner_model"),
                "solver_env": str(self.options.get("solver_env", "vlm-igenex")),
                "manip_backend": str(self.options.get("manip_backend", "rlbench"))}

    @property
    def solver_name(self):
        return "wiw_manip.main"

    def manip_root(self, workspace):
        return Path(workspace) / "downstream" / "world-in-world-manip"

    def solver_command(self, case, exp_id, workspace, world_model):
        instruments = self.instruments()
        argv = ["bash", str(self.manip_root(workspace) / "scripts" / "run_manip.sh"),
                instruments["solver_env"], exp_id, instruments["planner_model"],
                str(self.options.get("workers", 1)), ",".join(self.hosts("vllm_hosts")), world_model,
                "eval_sets=[" + ",".join(case.metadata["eval_sets"]) + "]", "wm_condition_mode=zero_shot_text",
                f"manip_backend={instruments['manip_backend']}",
                *[str(value) for value in self.options.get("solver_args", ())]]
        selected = self.selected_episodes_override(case.metadata.get("selected_episodes"))
        if selected:
            argv.append(selected)
        return argv

    def environment(self, workspace):
        environment = super().environment(workspace)
        native_envs = self.manip_root(workspace) / "wiw_manip" / "envs"
        pyrep_source = native_envs / "PyRep"
        roots = environment["PYTHONPATH"].split(os.pathsep)
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(self.manip_root(workspace)), *roots, str(native_envs), str(pyrep_source)))
        if self.options.get("simulator_root"):
            root = str(self.path("simulator_root"))
            environment.update(COPPELIASIM_ROOT=root, QT_QPA_PLATFORM_PLUGIN_PATH=root,
                               QT_QPA_PLATFORM="xcb", **self.simulator_environment())
        return environment

    def run_solver(self, case, exp_id, workspace, world_model, context):
        context.command(self.solver_command(case, exp_id, workspace, world_model), runtime=self.runtime_id,
                        cwd=self.manip_root(workspace), environment=self.environment(workspace),
                        name=f"{self.id}-solver", timeout_seconds=self.options.get("solver_timeout_seconds"))

    def run_evaluator(self, exp_id, workspace, context):
        return None  # wiw_manip scores each task itself and writes summary.json

    def evaluator_identity(self):
        return {"evaluator": "wiw_manip.evaluator (native per-task summary.json)"}

    def state_dir(self, exp_id, workspace):
        instruments = self.instruments()
        return (self.manip_root(workspace) / "running" / instruments["solver_env"] / instruments["manip_backend"]
                / instruments["planner_model"].split("/")[-1] / exp_id)

    def collect(self, exp_id, workspace, context):
        state = self.state_dir(exp_id, workspace)
        sets = [str(item) for item in self.options["eval_sets"]]
        output = context.work_dir / "world-in-world" / "manipulation-summary.json"
        results.collect_manipulation_summary(state, sets, output)
        manifest = context.work_dir / "world-in-world" / "manipulation-episodes.json"
        rows = results.manipulation_manifest(state, sets)
        selected = self.options.get("selected_episodes")
        expected_count = sum(len(pairs) for pairs in selected.values()) if selected else None
        if expected_count is not None and len(rows) != expected_count:
            raise ValueError(f"Manipulation subset expected {expected_count} episode artifacts but found {len(rows)}")
        write_json(manifest, {"task": self.task, "source_commit": PIN, "state_dir": str(state),
                              "evaluation_scope": "smoke_subset" if selected else "configured_tasks",
                              "selected_episodes": selected, "episodes": rows})
        return output, manifest

    def evaluate(self, cases, predictions, context):
        result = super().evaluate(cases, predictions, context)
        sets = set(cases[0].metadata.get("eval_sets", ()))
        complete = result.metadata["protocol_complete"] and sets == set(MANIPULATION_TASKS)
        return EvaluationResult(result.metrics, result.samples, result.artifacts, {
            **result.metadata, "protocol_complete": complete,
            "claim_level": "reproduction" if complete else "diagnostic", "eval_sets": sorted(sets)})


class _PromptProxyManipulation(WorldInWorldManipulation):
    """The pinned single-worker Hydra solver for language-conditioned manipulation."""
    solver_entry = WAN_MANIP_SOLVER_ENTRY
    solver_variables: ClassVar = {}

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("workers", 1) != 1:
            raise ValueError(f"{self.id}: the prompt proxy requires exactly one native solver worker")

    def solver_command(self, case, exp_id, workspace, world_model):
        instruments = self.instruments()
        argv = [
            "-u", str(self.solver_entry),
            f"--config-name={instruments['solver_env']}",
            f"exp_name={exp_id}",
            f"model_name={instruments['planner_model']}",  # Native wiw_manip Hydra key.
            "model_type=remote",
            f"igenex_host={world_model}",
            "eval_sets=[" + ",".join(case.metadata["eval_sets"]) + "]",
            "wm_condition_mode=zero_shot_text",
            f"manip_backend={instruments['manip_backend']}",
        ]
        selected = self.selected_episodes_override(case.metadata.get("selected_episodes"))
        if selected:
            argv.append(selected)
        argv.extend(str(value) for value in self.options.get("solver_args", ()))
        return argv

    def run_solver(self, case, exp_id, workspace, world_model, context):
        hosts = self.hosts("vllm_hosts")
        if len(hosts) != 1:
            raise ValueError(f"{self.id}: exactly one vLLM planner host is required for one worker")
        environment = self.environment(workspace)
        environment.update(self.solver_variables, remote_url=f"http://{hosts[0]}/v1")
        context.command(
            self.solver_command(case, exp_id, workspace, world_model),
            runtime=self.runtime_id,
            python=True,
            cwd=self.manip_root(workspace),
            environment=environment,
            name=f"{self.id}-solver",
            timeout_seconds=self.options.get("solver_timeout_seconds"),
        )


class CosmosWorldInWorldManipulation(_PromptProxyManipulation):
    """Cosmos-specific benchmark bridge for the historical prompt-conditioned proxy."""

    id = "cosmos-world-in-world-manipulation"
    name = "World-in-World Manipulation (Cosmos3 prompt-conditioned proxy)"
    bridge_type = CosmosWorldModelBridge
    solver_entry = COSMOS_MANIP_SOLVER_ENTRY
    solver_variables = {"DISPLAY": ":99"}

    def exp_id_for_case(self, case):
        # Pinned IgenexPlanner resolves this suffix to cosmos3_super_i2v and emits the
        # historical dict control instead of treating the control as generic text.
        return f"worldaakit-{case.id}_cosmos3_super_i2v"


class WanWorldInWorldManipulation(_PromptProxyManipulation):
    """Wan's historical text-conditioned prompt-proxy path for RLBench manipulation."""

    id = "wan-world-in-world-manipulation"
    name = "World-in-World Manipulation (Wan2.2 I2V-A14B prompt-conditioned proxy)"
    bridge_type = WanWorldModelBridge

    def exp_id_for_case(self, case):
        # The pinned IgenexPlanner uses this suffix to select Wan's text-conditioned route.
        return f"{super().exp_id_for_case(case)}_wan22_i2v_a14b"

    @property
    def solver_name(self):
        return "wan_manip_solver_entry.py -> downstream native IgenexPlanner"


class MatrixWorldInWorldManipulation(_PromptProxyManipulation):
    """RLBench prompt-proxy integration for the Matrix 3.5 camera-to-video adapter.

    The pinned WiW planner still owns proposal generation and task execution. Its existing
    ``_matrix_game_35`` exp-id dispatch emits the historical PROMPT_CONDITIONED_PROXY request;
    this benchmark bridge converts that request to typed image/text/camera model inputs.
    """

    id = "matrix-world-in-world-manipulation"
    name = "World-in-World Manipulation with Matrix Game 3.5 prompt proxy"
    protocol = CAMERA_TO_VIDEO
    inputs = SOLVER_CAMERA_INPUTS
    bridge_type = MatrixManipulationWorldModelBridge

    def cases(self, context):
        for case in super().cases(context):
            yield replace(case, parameters={"seed": 3407, "steps": 25, "cfg_scale": 5.0})

    def exp_id_for_case(self, case):
        # This exact suffix is recognized by the pinned IgenexPlanner as Matrix Game 3.5.
        return f"worldaakit-{case.id}_matrix_game_35"

    def environment(self, workspace):
        environment = super().environment(workspace)
        environment["WIW_WORLD_MODEL_NAME"] = "matrix_game_35"
        return environment

    @property
    def solver_name(self):
        return "wan_manip_solver_entry.py(matrix_game_35) -> IgenexPlanner PROMPT_CONDITIONED_PROXY"


class MatrixWorldInWorldIGNav(_MatrixWorldInWorld, WorldInWorldIGNav):
    id = "matrix-world-in-world-ignav"
    name = "World-in-World IGNav with Matrix 3.5 camera condition"
    protocol = CAMERA_TO_VIDEO
    inputs = SOLVER_CAMERA_INPUTS


__all__ = [
    "WorldInWorldIGNav", "WanWorldInWorldIGNav", "CosmosWorldInWorldIGNav", "MatrixWorldInWorldIGNav",
    "WorldInWorldManipulation", "WanWorldInWorldManipulation", "CosmosWorldInWorldManipulation",
    "MatrixWorldInWorldManipulation",
]
