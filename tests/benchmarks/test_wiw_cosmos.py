"""Historical Cosmos3 World-in-World request parity and Hydra entry contract."""

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.world_in_world_aeqa import CosmosWorldInWorldAEQA
from worldaakit.benchmarks.world_in_world_ar import CosmosWorldInWorldAR
from worldaakit.benchmarks.world_in_world import (
    CosmosWorldInWorldIGNav,
    CosmosWorldInWorldManipulation,
)
from worldaakit.models.cosmos3 import Cosmos3SuperImage2Video
from worldaakit.registry import Registry


def test_cosmos_aeqa_bridge_uses_historical_question_and_json_prompt(tmp_path):
    from worldaakit.benchmarks._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge

    bridge = CosmosWorldModelBridge(SimpleNamespace(), case=SimpleNamespace(id="q", metadata={"task": "AEQA"}),
                                    parameters={"frames": 81, "fps": 24, "height": 480, "width": 832},
                                    task_type="navigation", work_dir=tmp_path)
    request = {"save_dirs": [str(tmp_path / "candidate")], "prediction_context": [{
        "task": "aeqa", "question_id": "22c31dab-ea65-4752-b541-edcdb3c67108",
        "scene_id": "q3hn1WQ12rz", "question": "How many stories does this house have?"}]}
    prompt = bridge.prompt_for([4] + [1] * 13, request["save_dirs"][0], request, 0)
    payload = json.loads(prompt)
    assert payload == {
        "temporal_caption": "Question to answer through embodied exploration: How many stories does this house have? "
        "Predict future first-person views for this exact candidate camera-motion sequence: "
        + ", then ".join(["forward 0.2m"] * 13)
        + ". Preserve scene identity and geometry; do not answer the question in the generated video.",
        "duration": "3.375s", "fps": 24.0,
        "resolution": {"H": 480, "W": 832}, "aspect_ratio": "16,9",
    }
    with pytest.raises(ValueError, match="question context"):
        bridge.prompt_for([4, 1], request["save_dirs"][0], {"save_dirs": request["save_dirs"]}, 0)


def test_cosmos_aeqa_uses_context_forwarding_solver_entry():
    benchmark = CosmosWorldInWorldAEQA({"vllm_hosts": ["localhost:8000"],
                                  "grounding_sam2_host": "localhost:6002"})
    assert "context" in benchmark.solver_name


def test_cosmos_ar_and_ignav_keep_distinct_historical_captions(tmp_path):
    from worldaakit.benchmarks._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge

    arguments = {"parameters": {"frames": 81, "fps": 24, "height": 480, "width": 832},
                 "task_type": "navigation", "work_dir": tmp_path}
    ar = CosmosWorldModelBridge(SimpleNamespace(), case=SimpleNamespace(id="ar", metadata={"task": "AR"}),
                                **arguments)
    ar_caption = json.loads(ar.prompt_for([4, 1, 2], str(tmp_path / "candidate"), {}, 0))["temporal_caption"]
    assert ar_caption == ("A static first-person camera in an indoor environment follows this exact "
                          "sequence of camera motions: forward 0.2m, then turn left 22.5 degrees. "
                          "Preserve scene identity and geometry while predicting the resulting future views.")
    ignav = CosmosWorldModelBridge(SimpleNamespace(), case=SimpleNamespace(id="nav", metadata={"task": "IGNav"}),
                                   **arguments)
    (tmp_path / "goal_image.png").touch()
    nav_caption = json.loads(ignav.prompt_for([4, 1], str(tmp_path / "candidate"), {}, 0))["temporal_caption"]
    assert nav_caption == ("A static first-person camera in an indoor environment navigates toward the "
                           "target represented by the episode goal image and follows this exact candidate "
                           "sequence of camera motions: forward 0.2m. Preserve scene identity and geometry "
                          "while predicting the resulting future views.")


def test_cosmos_manipulation_keeps_the_historical_14_by_8_prompt_proxy():
    from worldaakit.benchmarks._backends.world_in_world.cosmos_bridge import CosmosWorldModelBridge

    bridge = CosmosWorldModelBridge(
        SimpleNamespace(), case=SimpleNamespace(id="manip", metadata={"task": "Manipulation"}),
        parameters={"frames": 81, "fps": 24, "height": 480, "width": 832},
        task_type="manipulation", work_dir="/tmp/unused-wiw-test",
    )
    trajectory = [[0.1 * step, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0, float(step % 2)]
                  for step in range(14)]
    control = {"instruction": "press the lit button", "wiw_pose_targets": trajectory,
               "protocol": "PROMPT_CONDITIONED_PROXY"}
    payload = json.loads(bridge.prompt_for(control, "/tmp/candidate", {"save_dirs": ["/tmp/candidate"]}, 0))
    waypoints = "; ".join(
        f"t{step:02d}=[" + ",".join(f"{value:.6f}" for value in row) + "]"
        for step, row in enumerate(trajectory)
    )
    assert payload == {
        "temporal_caption": (
            "A fixed third-person camera observes a robot arm perform this manipulation: press the lit button. "
            "Follow the candidate absolute end-effector trajectory exactly. "
            "Each waypoint is [x,y,z,qx,qy,qz,qw,gripper_open]: " + waypoints + ". "
            "Preserve the robot, objects, scene geometry, and physical continuity."
        ),
        "duration": "3.375s", "fps": 24.0, "resolution": {"H": 480, "W": 832},
        "aspect_ratio": "16,9",
    }


def test_cosmos_manip_solver_seam_emits_historical_control_dicts():
    import numpy as np

    from worldaakit.benchmarks._backends.world_in_world.cosmos_manip_solver_entry import prompt_proxy_controls

    trajectory = np.arange(14 * 8, dtype=np.float64).reshape(14, 8)
    controls = prompt_proxy_controls([trajectory], ["push the button"])
    assert controls == [{"instruction": "push the button", "wiw_pose_targets": trajectory.tolist(),
                         "protocol": "PROMPT_CONDITIONED_PROXY"}]
    with pytest.raises(ValueError, match=r"\[14,8\]"):
        prompt_proxy_controls([trajectory[:13]], [{"language_plan": "push the button"}])


def test_cosmos_manipulation_is_an_i2v_benchmark_and_bounds_native_episode_pairs():
    benchmark = CosmosWorldInWorldManipulation({
        "eval_sets": ["push_buttons"], "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
        "solver_env": "vlm-igenex", "planner_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        "vllm_hosts": ["localhost:8000"],
    })
    assert bind(Cosmos3SuperImage2Video.spec(), benchmark.spec()).endpoint == "i2v"
    case = next(benchmark.cases(None))
    assert case.metadata["selected_episodes"] == {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]}
    argv = benchmark.solver_command(case, benchmark.exp_id_for_case(case), "/tmp/worldaakit-unit",
                                    "127.0.0.1:7000")
    assert argv[1].endswith("cosmos_manip_solver_entry.py")
    assert argv[3] == "exp_name=worldaakit-manipulation-push_buttons-subset4_cosmos3_super_i2v"
    assert "+selected_episodes={push_buttons:[[0,0],[1,0],[2,0],[3,0]]}" in argv
    assert "wm_condition_mode=zero_shot_text" in argv


def test_manipulation_links_external_rlbench_data_into_private_source_view(tmp_path, monkeypatch):
    data_root = tmp_path / "legacy-rlbench-data"
    for variation in range(4):
        (data_root / "push_buttons" / f"variation{variation}" / "episodes" / "episode0").mkdir(parents=True)
    benchmark = CosmosWorldInWorldManipulation({
        "eval_sets": ["push_buttons"],
        "manip_data": str(data_root),
        "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
        "solver_env": "vlm-igenex", "planner_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        "vllm_hosts": ["localhost:8000"],
    })

    def materialize_source_view(_name, destination, exclude=()):
        destination.mkdir(parents=True)
        return destination

    monkeypatch.setattr(benchmark, "source_view", materialize_source_view)

    workspace = benchmark.materialize(SimpleNamespace(work_dir=tmp_path / "run"))
    linked_data = workspace / "downstream" / "world-in-world-manip" / "data" / "push_buttons"
    assert linked_data.is_symlink()
    assert linked_data.resolve() == (data_root / "push_buttons").resolve()
    assert len(benchmark.runtime_for_run().assets) == 4


@pytest.mark.parametrize("benchmark", [CosmosWorldInWorldAR, CosmosWorldInWorldIGNav, CosmosWorldInWorldAEQA])
def test_historical_cosmos_diffusers_model_binds_to_navigation(benchmark):
    assert bind(Cosmos3SuperImage2Video.spec(), benchmark.spec()).endpoint == "i2v"
    assert Registry.discover().benchmark(benchmark.id) is benchmark


def test_cosmos_manip_native_entry_composes_filesystem_config_and_calls_solver(monkeypatch, tmp_path):
    """Catch Hydra's module-based config lookup, which fails for the pinned configs directory."""
    bridge_path = (
        Path(__file__).parents[2]
        / "src/worldaakit/benchmarks/_backends/world_in_world/cosmos_manip_solver_entry.py"
    )
    spec = importlib.util.spec_from_file_location("cosmos_manip_solver_entry_test", bridge_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    observed = {}
    hydra = ModuleType("hydra")

    def initialize_config_dir(*, version_base, config_dir):
        observed["initialize"] = {"version_base": version_base, "config_dir": config_dir}
        return nullcontext()

    def compose(*, config_name, overrides):
        observed["compose"] = {"config_name": config_name, "overrides": overrides}
        return {"resolved": True}

    hydra.initialize_config_dir = initialize_config_dir
    hydra.compose = compose
    monkeypatch.setitem(sys.modules, "hydra", hydra)

    native_calls = []
    decorated_entry = SimpleNamespace(__wrapped__=lambda cfg: native_calls.append(cfg))
    module.invoke_native_main(
        decorated_entry,
        tmp_path,
        ["--config-name=vlm-igenex", "exp_name=smoke", "model_type=remote"],
    )

    assert observed == {
        "initialize": {"version_base": None, "config_dir": str(tmp_path.resolve())},
        "compose": {"config_name": "vlm-igenex", "overrides": ["exp_name=smoke", "model_type=remote"]},
    }
    assert native_calls == [{"resolved": True}]
