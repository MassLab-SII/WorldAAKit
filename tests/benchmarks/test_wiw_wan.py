"""CPU contracts for historical Wan World-in-World prompt control, navigation, and manipulation."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from worldaakit._engine.planner import bind
from worldaakit.benchmarks._backends.world_in_world.wan_bridge import (
    WanWorldModelBridge,
    historical_wan_prompt,
)
from worldaakit.benchmarks.world_in_world_aeqa import WanWorldInWorldAEQA
from worldaakit.benchmarks.world_in_world_ar import WanWorldInWorldAR
from worldaakit.benchmarks.world_in_world import WanWorldInWorldIGNav
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.models.wan2p2 import Wan2p2I2VA14BOfficial, Wan2p2TI2V5BOfficial
from worldaakit.registry import Registry


@pytest.mark.parametrize("benchmark", (WanWorldInWorldAR, WanWorldInWorldIGNav, WanWorldInWorldAEQA))
def test_official_wan_binds_to_task(benchmark):
    assert bind(Wan2p2TI2V5BOfficial.spec(), benchmark.spec()).endpoint == "i2v"


def test_registry_discovers_wan_benchmarks_and_official_model():
    registry = Registry.discover()
    assert registry.model("wan2.2-ti2v-5b-official") is Wan2p2TI2V5BOfficial
    for task in ("ar", "ignav", "aeqa"):
        assert registry.benchmark(f"wan-world-in-world-{task}").id == f"wan-world-in-world-{task}"


def test_historical_wan_action_and_goal_prompt(tmp_path):
    actions = [0, 1, 2, 4]
    ar = historical_wan_prompt(actions, tmp_path, task="AR")
    assert "forward 0.2m, then turn left 22.5 degrees, then stop" in ar
    assert "Static first-person camera" in ar
    (tmp_path / "goal_image.png").touch()
    ignav = historical_wan_prompt(actions, tmp_path / "candidate", task="IGNav")
    assert "Navigate toward the target represented by the episode goal image" in ignav
    with pytest.raises(ValueError, match="question context"):
        historical_wan_prompt(actions, tmp_path, task="AEQA")
    aeqa = historical_wan_prompt(actions, tmp_path, task="AEQA",
                                  context={"task": "aeqa", "question": "What color is the sofa?"})
    assert "What color is the sofa?" in aeqa


def test_wan_aeqa_solver_entry_forwards_historical_question_to_video_request(tmp_path):
    from worldaakit.benchmarks._backends.world_in_world import wan_solver_entry

    sent = []

    class PinnedAEQASolver:
        def _highlevel_planning_imagine(self, datum, ith_action, st):
            return [{"Action Plan": "Move towards the TV", "Answer": None}]

        def imagine_by_model_type(self, datum, st, ith_action, *arguments, **kwargs):
            return self.send_batch_to_server(
                SimpleNamespace(numpy=lambda: np.asarray([[4, 1]])),
                [str(tmp_path / "PredA-0")],
                SimpleNamespace(numpy=lambda: np.zeros((1, 3, 480, 480), dtype=np.uint8)),
            )

    modules = {
        "downstream.solver_AEQA": SimpleNamespace(AEQASolver=PinnedAEQASolver),
        "downstream.utils.worker_manager": SimpleNamespace(
            check_inputdict=lambda payload: None,
            write_framed=lambda socket, payload: sent.append(payload),
            read_framed=lambda socket: {"pred_frames": "native-result"}),
    }
    with patch.dict(sys.modules, modules):
        solver = wan_solver_entry.aeqa_solver_class()()
        solver.args = SimpleNamespace(world_model_name="worldaakit")
        solver.igenex_sock = object()
        solver.WM_remote_mode = False
        datum = {"question_id": "qid-1", "question": "What is above the TV?",
                 "scene_id": "/scenes/BFRyYbPCCPE.glb"}
        plan = solver._highlevel_planning_imagine(datum, 1, object())
        assert plan[0]["Action Plan"] == "Move towards the TV"
        assert solver.imagine_by_model_type(datum, object(), 1) == {"pred_frames": "native-result"}
    assert sent[0]["request_model_name"] == "worldaakit"
    assert sent[0]["b_action"].tolist() == [[4, 1]]
    assert sent[0]["b_image"].shape == (1, 3, 480, 480)
    assert sent[0]["prediction_context"] == [{
        "task": "aeqa", "question_id": "qid-1", "question": "What is above the TV?",
        "scene_id": "BFRyYbPCCPE", "original_plan_control": plan,
    }]


def test_wan_bridge_consumes_original_batched_context_and_matches_saved_prompt(tmp_path):
    import json

    historical = json.loads((Path(__file__).resolve().parents[1] / "fixtures/wiw_wan_aeqa_request.json").read_text())
    bridge = WanWorldModelBridge(SimpleNamespace(), case=SimpleNamespace(id="qid-1", metadata={"task": "AEQA"}),
                                 parameters={}, task_type="navigation", work_dir=tmp_path)
    context = {"task": "aeqa", "question": historical["question"],
               "question_id": historical["question_id"], "scene_id": historical["scene_id"]}
    prompt = bridge.prompt_for(historical["action_ids"], str(tmp_path / "PredA-0"),
                               {"save_dirs": [str(tmp_path / "PredA-0")],
                                "prediction_context": [context]}, 0)
    assert prompt == historical["prompt"]


def test_wan_bridge_passes_historical_prompt_and_first_frame_to_model(tmp_path):
    from PIL import Image

    captured = []
    video = tmp_path / "native.mp4"
    video.write_bytes(b"fixture")

    def invoke(request):
        captured.append(request)
        return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                              request_id=request.id, provenance={"model": "wan2.2-ti2v-5b-official"})

    model = SimpleNamespace(binding=SimpleNamespace(inputs={"image": "image", "prompt": "prompt"},
                                                      outputs={"video": "video"}),
                            endpoint=SimpleNamespace(id="i2v"), invoke=invoke)
    bridge = WanWorldModelBridge(model, case=SimpleNamespace(id="qid-1", metadata={"task": "AEQA"}),
                                 parameters={"seed": 42}, task_type="navigation", work_dir=tmp_path,
                                 frame_size=(4, 4))
    candidate = tmp_path / "PredA-0"
    candidate.mkdir()
    first_frame = np.full((3, 4, 4), 73, dtype=np.uint8)
    payload = {"b_action": np.array([[4, 1]]), "save_dirs": [str(candidate)],
               "b_image": np.array([first_frame]), "request_model_name": "worldaakit",
               "prediction_context": [{"task": "aeqa", "question": "What is above the TV?",
                                       "question_id": "qid-1", "scene_id": "BFRyYbPCCPE"}]}
    with patch("worldaakit.benchmarks._backends.world_in_world.bridge.read_video_frames",
               return_value=[np.full((4, 4, 3), 73, dtype=np.uint8)] * 14):
        reply = bridge.handle(payload)
    request = captured[0]
    assert request.inputs["prompt"].data.startswith(
        "Question to answer through embodied exploration: What is above the TV? ")
    assert "stop, then forward 0.2m" in request.inputs["prompt"].data
    with Image.open(request.inputs["image"].uri) as image:
        assert image.size == (4, 4)
        assert image.convert("RGB").getpixel((0, 0)) == (73, 73, 73)
    assert reply["pred_frames"].shape == (1, 14, 3, 4, 4)


def test_wan_aeqa_example_uses_context_forwarding_entry():
    benchmark = WanWorldInWorldAEQA({"data": "/tmp/data", "environment": "habitat-env",
                                    "vllm_hosts": ["localhost:8000"],
                                    "grounding_sam2_host": "localhost:6002"})
    case = next(benchmark.cases(None))
    command = benchmark.solver_command(case, "exp", Path("/tmp/source"), "localhost:7000")
    assert command[1].endswith("wan_solver_entry.py")
    assert "--defer_official_eval" in command
    assert "--episode_index_last" not in command


def test_wan_aeqa_rejects_spawn_workers_that_lose_the_solver_seam():
    with pytest.raises(ValueError, match="one solver worker"):
        WanWorldInWorldAEQA({"workers": 2})


def test_wan_examples_preserve_subset_and_native_protocol():
    import yaml

    root = Path(__file__).parents[2] / "examples/world-in-world"
    for task in ("ar", "ignav", "aeqa"):
        suite = yaml.safe_load((root / f"wan-{task}.yaml").read_text())
        run = suite["runs"][0]
        assert run["model"]["id"] == "wan2.2-ti2v-5b-official"
        assert run["model"]["options"]["convert_model_dtype"] is True
        assert run["benchmark"]["id"] == f"wan-world-in-world-{task}"
        assert run["benchmark"]["options"]["limit"] == 4
        parameters = run["model"]["parameters"]
        assert parameters == {"seed": 42, "frames": 81, "steps": 10, "guidance": 6.0,
                              "shift": 5.0, "fps": 24, "width": 832, "height": 480,
                              "image_preprocess": "native"}


def _control():
    return {
        "instruction": "slide the red block to the matching color target",
        "wiw_pose_targets": np.zeros((14, 8), dtype=np.float64).tolist(),
        "protocol": "PROMPT_CONDITIONED_PROXY",
    }


def _expected_prompt():
    return (
        "Predict a plausible future visual sequence from the current robot-camera observation "
        "that illustrates this high-level manipulation plan: slide the red block to the matching "
        "color target. Preserve the objects, scene, and robot embodiment. This is a text-conditioned "
        "proxy prediction, not an exact trajectory-conditioned simulation."
    )


def _load_wan_manip_entry():
    entry_path = (Path(__file__).parents[2] / "src/worldaakit/benchmarks/_backends/world_in_world/"
                  "wan_manip_solver_entry.py")
    assert entry_path.is_file(), "missing Wan Manipulation solver bridge entry"
    spec = importlib.util.spec_from_file_location("wan_manip_solver_entry_test", entry_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wan_manipulation_prompt_matches_historical_text_proxy():
    prompt = historical_wan_prompt(_control(), "/tmp/candidate", task="Manipulation")

    assert prompt == _expected_prompt()


@pytest.mark.parametrize(
    "control, message",
    [
        ({"instruction": "move", "wiw_pose_targets": np.zeros((14, 8)).tolist(), "protocol": "action"},
         "PROMPT_CONDITIONED_PROXY"),
        ({"instruction": "move", "wiw_pose_targets": np.zeros((13, 8)).tolist(),
          "protocol": "PROMPT_CONDITIONED_PROXY"}, "got \\(13, 8\\)"),
        ({"instruction": "  ", "wiw_pose_targets": np.zeros((14, 8)).tolist(),
          "protocol": "PROMPT_CONDITIONED_PROXY"}, "language plan"),
    ],
)
def test_wan_manipulation_prompt_rejects_invalid_proxy_controls(control, message):
    with pytest.raises(ValueError, match=message):
        historical_wan_prompt(control, "/tmp/candidate", task="Manipulation")


def test_wan_manipulation_bridge_sends_only_image_and_historical_prompt(tmp_path):
    captured = []
    video_path = tmp_path / "generated.mp4"
    video_path.write_bytes(b"fixture-video")

    def invoke(request):
        captured.append(request)
        return ArtifactBundle(
            request.case_id,
            {"video": Artifact.file("core.video", video_path)},
            request_id=request.id,
            provenance={"model": "wan2.2-i2v-a14b-official"},
        )

    model = SimpleNamespace(
        binding=SimpleNamespace(inputs={"image": "image", "prompt": "prompt"},
                                outputs={"video": "video"}),
        endpoint=SimpleNamespace(id="i2v"),
        invoke=invoke,
    )
    bridge = WanWorldModelBridge(
        model,
        case=SimpleNamespace(id="manipulation-smoke", metadata={"task": "Manipulation"}),
        parameters={"seed": 42},
        task_type="manipulation",
        work_dir=tmp_path,
        frame_size=(480, 480),
    )
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    observation = np.full((1, 3, 480, 480), 31, dtype=np.uint8)
    fixture_frames = [np.full((480, 480, 3), 31, dtype=np.uint8)]

    with patch("worldaakit.benchmarks._backends.world_in_world.bridge.read_video_frames",
               return_value=fixture_frames):
        reply = bridge.handle({
            "b_action": [_control()],
            "b_image": observation,
            "save_dirs": [str(candidate)],
            "request_model_name": "wan22_i2v_a14b",
        })

    assert len(captured) == 1
    assert set(captured[0].inputs) == {"image", "prompt"}
    assert captured[0].inputs["prompt"].data == _expected_prompt()
    assert reply["pred_frames"].shape == (1, 14, 3, 480, 480)
    assert reply["pred_frames"].dtype == np.uint8


def test_wan_manip_solver_entry_encodes_native_14_by_8_proxy_control():
    entry = _load_wan_manip_entry()
    trajectory = np.arange(14 * 8, dtype=np.float64).reshape(14, 8)

    controls = entry.prompt_proxy_controls([trajectory], [{"language_plan": "slide the block"}])

    assert controls == [{
        "instruction": "slide the block",
        "wiw_pose_targets": trajectory.tolist(),
        "protocol": "PROMPT_CONDITIONED_PROXY",
    }]


def test_wan_manip_solver_entry_forwards_proxy_but_not_action_conditioning(monkeypatch, tmp_path):
    entry = _load_wan_manip_entry()
    sent = []
    checked = []

    class NativePlanner:
        def imagine_by_model_type(self, *args, **kwargs):
            raise AssertionError("Wan prompt-proxy route must not fall through to generic action handling")

    manager = SimpleNamespace(
        check_inputdict=lambda payload: checked.append(payload),
        write_framed=lambda sock, payload: sent.append((sock, payload)),
        read_framed=lambda sock: {"pred_frames": "fixture"},
    )
    planner_module = SimpleNamespace(IgenexPlanner=NativePlanner)
    monkeypatch.setitem(sys.modules, "downstream.utils.worker_manager", manager)
    monkeypatch.setitem(sys.modules, "wiw_manip.planner.igenex_planner", planner_module)
    planner_type = entry.wan_igenex_planner_class()
    planner = planner_type()
    planner.world_model_type = "text"  # world_model_name stays the adapter class default
    planner.igenex_sock = object()
    trajectory = np.arange(14 * 8, dtype=np.float64).reshape(14, 8)
    image = SimpleNamespace(numpy=lambda: np.zeros((1, 3, 480, 480), dtype=np.uint8))
    save_dir = str(tmp_path / "candidate-0")

    result = planner.imagine_by_model_type([trajectory], [{"language_plan": "slide the block"}],
                                           image, [save_dir])

    assert result == {"pred_frames": "fixture"}
    assert len(checked) == len(sent) == 1
    payload = sent[0][1]
    assert payload["request_model_name"] == "wan22_i2v_a14b"
    assert payload["b_action"] == [{
        "instruction": "slide the block",
        "wiw_pose_targets": trajectory.tolist(),
        "protocol": "PROMPT_CONDITIONED_PROXY",
    }]
    assert payload["prediction_context"] == [{
        "task": "manip", "candidate_id": save_dir, "task_instruction": "slide the block",
        "candidate_trajectory": trajectory.tolist(),
        "embodiment_id": "franka_panda_parallel_gripper",
    }]
    assert np.array_equal(payload["b_image"], image.numpy())
    assert payload["return_objects"] == [True]


def test_wan_a14b_manipulation_benchmark_is_registered_and_protocol_compatible():
    registry = Registry.discover()
    benchmark = registry.benchmark("wan-world-in-world-manipulation")

    assert bind(Wan2p2I2VA14BOfficial.spec(), benchmark.spec()).endpoint == "i2v"


def test_wan_manipulation_command_preserves_exact_single_episode_filter():
    registry = Registry.discover()
    benchmark_type = registry.benchmark("wan-world-in-world-manipulation")
    benchmark = benchmark_type({
        "environment": "/env/wiw-manip/bin/python",
        "data": "/data/world-in-world",
        "manip_data": "/data/rlbench",
        "eval_sets": ["slide_block_to_color_target"],
        "selected_episodes": {"slide_block_to_color_target": [[0, 0]]},
        "vllm_hosts": ["localhost:8000"],
        "planner_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        "solver_env": "vlm-igenex",
    })
    case = next(benchmark.cases(None))
    command = benchmark.solver_command(case, benchmark.exp_id_for_case(case),
                                       Path("/run/source"), "127.0.0.1:65000")

    assert any(str(value).endswith("wan_manip_solver_entry.py") for value in command)
    assert "+selected_episodes={slide_block_to_color_target:[[0,0]]}" in command
    assert "wm_condition_mode=zero_shot_text" in command


def test_wan_manipulation_solver_uses_declared_python39_runtime_and_keeps_subset(tmp_path):
    benchmark_type = Registry.discover().benchmark("wan-world-in-world-manipulation")
    benchmark = benchmark_type({
        "environment": "/env/wiw-repro-manip/bin/python",
        "data": "/data/world-in-world",
        "manip_data": "/data/rlbench",
        "eval_sets": ["slide_block_to_color_target"],
        "selected_episodes": {"slide_block_to_color_target": [[0, 0]]},
        "vllm_hosts": ["127.0.0.1:8000"],
        "gpu": "7",
        "planner_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        "solver_env": "vlm-igenex",
    })
    case = next(benchmark.cases(None))
    calls = []
    context = SimpleNamespace(command=lambda *args, **kwargs: calls.append((args, kwargs)))

    benchmark.run_solver(case, "smoke-one", tmp_path, "127.0.0.1:65000", context)

    assert len(calls) == 1
    command, options = calls[0]
    assert options["runtime"] == benchmark.runtime_id
    assert options["python"] is True
    assert "+selected_episodes={slide_block_to_color_target:[[0,0]]}" in command[0]
    assert tmp_path / "downstream/world-in-world-manip" == options["cwd"]
    assert options["environment"]["remote_url"] == "http://127.0.0.1:8000/v1"
    assert options["environment"]["CUDA_VISIBLE_DEVICES"] == "7"


def test_world_in_world_source_pins_vendored_pyrep_submodule():
    from worldaakit.benchmarks.world_in_world import SOURCE

    assert SOURCE["submodules"]["downstream/world-in-world-manip/wiw_manip/envs/PyRep"] == {
        "url": "https://github.com/stepjam/PyRep.git",
        "revision": "8f420be8064b1970aae18a9cfbc978dfb15747ef",
    }
