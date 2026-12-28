"""World-in-World: the benchmark serves the world model under test on the solver's socket."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from worldaakit import Artifact, ArtifactBundle, ModelAdapter
from worldaakit._engine.planner import Binding, Planner
from worldaakit.benchmarks._backends.world_in_world import bridge, results
from worldaakit.benchmarks.world_in_world_aeqa import WorldInWorldAEQA
from worldaakit.benchmarks.world_in_world_ar import WorldInWorldAR
from worldaakit.benchmarks.world_in_world import (
    PIN, WORLD_MODEL_NAME, CosmosWorldInWorldManipulation,
    WorldInWorldIGNav, WorldInWorldManipulation,
)
from worldaakit.contracts import Endpoint
from worldaakit.io import digest_file, read_json, write_json
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import load_suite
from worldaakit.runtime import compile_runtime
from dataclasses import replace

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - the CPU suite normally has both
    cv2 = np = None

RUNTIME = {"environment": sys.executable, "vllm_hosts": ["localhost:8000"]}
ENTRY = Path(bridge.__file__).with_name("evaluator_entry.py")


def write_video(path, frames=5, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, size)
    try:
        for index in range(frames):
            writer.write(np.full((size[1], size[0], 3), min(255, 20 + 40 * index), dtype=np.uint8))
    finally:
        writer.release()


class FakeWorldModel(ModelAdapter):
    """An image-to-video model that records its prompts; it stands in for any I2V adapter."""

    id = "fixture-world-model"
    version = "1"
    # No seed default: the benchmark's suggestion applies (user > model default > benchmark).
    endpoints = {"i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters={
        "type": "object", "additionalProperties": False,
        "properties": {"seed": {"type": "integer"}, "frames": {"type": "integer", "default": 5}}})}

    def predict(self, request):
        output = self.context.output_path(request, "video.mp4")
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(output, frames=request.parameters["frames"])
        with (Path(self.context.run_dir) / "world-model-events.jsonl").open("a") as stream:
            stream.write(json.dumps({"prompt": request.inputs["prompt"].data, "image": request.inputs["image"].uri,
                                     "parameters": request.parameters}) + "\n")
        return {"video": output}


class FixtureAR(WorldInWorldAR):
    """The AR benchmark against a fixture solver: no habitat imports, rollout in-process."""

    id = "fixture-world-in-world-ar"
    runtime = replace(WorldInWorldAR.runtime, imports=())


def fake_source(root):
    """A stand-in for the pinned checkout: a fixture solver and evaluator plus the source marker."""
    source = root / "source"
    (source / "downstream").mkdir(parents=True)
    (source / "downstream" / "__init__.py").write_text("")
    (source / "downstream" / "solver_AR.py").write_text(textwrap.dedent('''
        import argparse, json, os, pickle, socket, struct
        import numpy as np

        parser = argparse.ArgumentParser()
        for flag in ("--exp_id", "--WM_host", "--world_model_type", "--world_model_name", "--planner_model",
                     "--answerer_model", "--sam2_host"):
            parser.add_argument(flag)
        parser.add_argument("--vllm_host", nargs="+")
        parser.add_argument("--worker_num", type=int)
        parser.add_argument("--episode_index_last", type=int, default=3)
        parser.add_argument("--use_WM", action="store_true")
        args, unused = parser.parse_known_args()
        assert args.use_WM and args.world_model_type == "text", args
        root = f"downstream/states/AR_{args.exp_id}"
        save_dirs = [os.path.abspath(f"{root}/igenex/PredA-{i}") for i in range(2)]
        for path in save_dirs:
            os.makedirs(path)
        request = {"b_action": np.array([[4, 1, 1] + [1] * 11, [4, 2, 2] + [1] * 11], dtype=np.int64),
                   "save_dirs": save_dirs, "request_model_name": args.world_model_name,
                   "b_image": np.full((2, 3, 48, 64), 7, dtype=np.uint8), "return_objects": [True, True]}
        host, port = args.WM_host.split(":")
        with socket.create_connection((host, int(port))) as sock:
            data = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)
            sock.sendall(struct.pack(">I", len(data)) + data)
            header = b""
            while len(header) < 4:
                header += sock.recv(4 - len(header))
            size, payload = struct.unpack(">I", header)[0], b""
            while len(payload) < size:
                payload += sock.recv(size - len(payload))
        reply = pickle.loads(payload)
        assert reply["pred_frames"].shape == (2, 14, 3, 24, 32), reply["pred_frames"].shape
        assert reply["pred_frames"].dtype == np.uint8
        for index in range(args.episode_index_last):
            episode = f"{root}/scene/E{index:03d}"
            os.makedirs(f"{episode}/A000")
            with open(f"{episode}/metrics.jsonl", "w") as handle:
                json.dump({"pred": "chair", "traj_len": 1}, handle)
            with open(f"{episode}/A000/planner_next-1.json", "w") as handle:
                json.dump({"action": "stop"}, handle)
        with open(f"{root}/solver-argv.json", "w") as handle:
            json.dump({"args": vars(args), "unused": unused, "frames": reply["pred_frames"].shape}, handle)
    '''))
    (source / "downstream" / "evaluator.py").write_text(textwrap.dedent('''
        import glob, json, os

        class Evaluator:
            def __init__(self, scorer_args, saver_args, blind_result_path="", dataset_args=None, **kwargs):
                self.root = f"downstream/states/{saver_args['task']}_{saver_args['exp_id']}"
                self.dataset_args, self.key = dataset_args, scorer_args["openai_key"]

            def run(self):
                episodes = sorted(glob.glob(f"{self.root}/*/E*/metrics.jsonl"))
                details = {path: {"score": index % 2, "traj_len": 1, "QA": {"pred": "chair", "gt": "chair"}}
                           for index, path in enumerate(episodes)}
                correct = sum(item["score"] for item in details.values())
                with open(f"{self.root}/metrics.jsonl", "w") as handle:
                    json.dump({"summary": {"total_size": len(details), "correct": correct,
                                           "accuracy": correct / len(details), "mean_traj_len": 1.0},
                               "details": details, "dataset_args": self.dataset_args, "openai_key": self.key}, handle)
    '''))
    files = {str(path.relative_to(source)): {"sha256": digest_file(path)}
             for path in source.rglob("*") if path.is_file()}
    write_json(source / ".worldaakit-source.json", {"definition": {"revision": PIN}, "files": files})
    data = root / "data"
    for name in ("WIW_datasets/eval_datasets/AR", "scene_datasets/mp3d"):
        (data / name).mkdir(parents=True)
    return source, data


def model_handle(invoke):
    endpoint = Endpoint.from_value(IMAGE_TEXT_TO_VIDEO, id="i2v")
    return SimpleNamespace(endpoint=endpoint, invoke=invoke,
                           binding=Binding("i2v", {"image": "image", "prompt": "prompt"}, {"video": "video"}))


def framed_roundtrip(served, request):
    host, port = served.address.split(":")
    with socket.create_connection((host, int(port))) as sock:
        bridge.write_framed(sock, request)
        try:
            return bridge.read_framed(sock)
        except EOFError:
            if served.error is not None:
                raise AssertionError(f"the bridge failed: {served.error!r}") from served.error
            raise


class WorldInWorldTest(unittest.TestCase):
    def test_official_environments_do_not_run_adapter_workers(self):
        for cls in (WorldInWorldAR, WorldInWorldIGNav, WorldInWorldAEQA, WorldInWorldManipulation):
            with self.subTest(benchmark=cls.id):
                options = {"environment": "/envs/wiw39/bin/python", "data": "/data/wiw"}
                if cls is WorldInWorldManipulation:
                    options["eval_sets"] = ["push_buttons"]
                benchmark = cls(options)
                self.assertFalse(benchmark.execution)
                requirement = benchmark.requirements_for_run()[benchmark.runtime_id]
                self.assertEqual(requirement["python"], "/envs/wiw39/bin/python")
                self.assertEqual(requirement["imports"], list(benchmark.runtime.imports))
                self.assertEqual(requirement["python_checks"], [])

    def test_official_processes_keep_the_selected_gpu(self):
        for options, expected in (({}, "0"), ({"gpu": 3}, "3"), ({"gpu": 3, "gpus": [1, 2]}, "1,2")):
            for cls in (WorldInWorldAR, WorldInWorldManipulation):
                with self.subTest(benchmark=cls.id, options=options):
                    benchmark = cls({**options, "eval_sets": ["push_buttons"]} if cls is WorldInWorldManipulation
                                    else options)
                    self.assertEqual(benchmark.environment(Path("/ws"))["CUDA_VISIBLE_DEVICES"], expected)
    def test_official_environment_does_not_require_worldaakit_worker_for_any_task(self):
        configurations = (
            (WorldInWorldAR, {"sam2_host": "sam:6001"}),
            (WorldInWorldIGNav, {}),
            (WorldInWorldAEQA, {"grounding_sam2_host": "sam:6002"}),
            (WorldInWorldManipulation, {"eval_sets": ["push_buttons"]}),
        )
        for benchmark_type, task_options in configurations:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/tmp/wiw-data",
                                            "environment": "legacy-world-in-world"})
                compiled = compile_runtime(benchmark)
                official = compiled.requirements[benchmark.runtime_id]
                self.assertEqual(official["kind"], "conda")
                self.assertEqual(official["env_name"], "legacy-world-in-world")
                self.assertTrue(any("import " in check for check in official["python_checks"]))
                self.assertNotIn("worldaakit._engine.worker",
                                 "\n".join(official.get("python_checks", [])))

    def test_habitat_solver_runtime_exposes_the_existing_habitat_lab_checkout(self):
        habitat_root = "/repro/src/habitat-lab"
        configurations = (
            (WorldInWorldAR, {"sam2_host": "sam:6001"}),
            (WorldInWorldIGNav, {}),
            (WorldInWorldAEQA, {"grounding_sam2_host": "sam:6002"}),
        )
        for benchmark_type, task_options in configurations:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/repro/data",
                                            "habitat_source_root": habitat_root})
                paths = benchmark.environment(Path("/run/backend/world-in-world"))["PYTHONPATH"].split(os.pathsep)
                self.assertIn("/run/backend/world-in-world", paths)
                self.assertIn(f"{habitat_root}/habitat-lab", paths)
                self.assertIn(f"{habitat_root}/habitat-baselines", paths)

                requirement = compile_runtime(benchmark).requirements[benchmark.runtime_id]
                self.assertIn(f"{habitat_root}/habitat-lab", requirement["environment"]["PYTHONPATH"])
                self.assertIn(f"{habitat_root}/habitat-baselines", requirement["environment"]["PYTHONPATH"])
                self.assertIn("habitat", requirement["imports"])
                self.assertIn("habitat_baselines", requirement["imports"])

    def test_all_native_world_in_world_runtimes_expose_open_eqa_for_shared_evaluator(self):
        configurations = (
            (WorldInWorldAR, {"sam2_host": "sam:6001"}),
            (WorldInWorldIGNav, {}),
            (WorldInWorldAEQA, {"grounding_sam2_host": "sam:6002"}),
            (WorldInWorldManipulation, {"eval_sets": ["push_buttons"]}),
        )
        for benchmark_type, task_options in configurations:
            with self.subTest(benchmark=benchmark_type.id):
                benchmark = benchmark_type({**RUNTIME, **task_options, "data": "/repro/data",
                                            **({"manip_data": "/repro/rlbench"}
                                               if benchmark_type is WorldInWorldManipulation else {})})
                paths = benchmark.environment(Path("/run/backend/world-in-world"))["PYTHONPATH"].split(os.pathsep)
                self.assertIn("/run/backend/world-in-world/subtrees/open-eqa", paths)

    def test_manipulation_runtime_checks_vendored_pyrep_and_simulator_library_path(self):
        simulator = "/sim/CoppeliaSim"
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/native/libs"}):
            benchmark = WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"],
                                                  "data": "/data/world-in-world",
                                                  "manip_data": "/data/rlbench",
                                                  "simulator_root": simulator,
                                                  "environment": "wiw-repro-manip"})
            compiled = compile_runtime(benchmark)
            requirement = compiled.requirements[benchmark.runtime_id]
            environment = requirement["environment"]
            self.assertIn("/downstream/world-in-world-manip/wiw_manip/envs/PyRep",
                          environment["PYTHONPATH"])
            self.assertIn("/downstream/world-in-world-manip/wiw_manip/envs",
                          environment["PYTHONPATH"])
            self.assertEqual(environment["LD_LIBRARY_PATH"], simulator + os.pathsep + "/existing/native/libs")
            checks = "\n".join(requirement["python_checks"])
            self.assertIn("import hydra, omegaconf, pyrep, amsolver, gymnasium", checks)
            self.assertNotIn("import rlbench", checks)
            command_environment = benchmark.environment(Path("/tmp/wiw-work"))
            self.assertIn(
                "/tmp/wiw-work/downstream/world-in-world-manip/wiw_manip/envs/PyRep",
                command_environment["PYTHONPATH"].split(os.pathsep),
            )
            self.assertIn(
                "/tmp/wiw-work/downstream/world-in-world-manip/wiw_manip/envs",
                command_environment["PYTHONPATH"].split(os.pathsep),
            )
            self.assertEqual(command_environment["LD_LIBRARY_PATH"],
                             simulator + os.pathsep + "/existing/native/libs")

    def test_native_solver_commands_use_the_benchmark_runtime(self):
        configurations = (
            (WorldInWorldAR, {"sam2_host": "sam2:6001"}),
            (WorldInWorldIGNav, {}),
            (WorldInWorldAEQA, {"grounding_sam2_host": "grounding:6002"}),
            (WorldInWorldManipulation, {
                "eval_sets": ["push_buttons"],
                "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            }),
            (CosmosWorldInWorldManipulation, {
                "eval_sets": ["push_buttons"],
                "selected_episodes": {"push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            }),
        )
        for benchmark_type, task_options in configurations:
            with self.subTest(benchmark=benchmark_type.id):
                options = {**RUNTIME, **task_options, "data": "/tmp/wiw-data",
                           "environment": "legacy-world-in-world"}
                if "eval_sets" in task_options:
                    options["manip_data"] = "/tmp/wiw-manip-data"
                benchmark = benchmark_type(options)
                case = next(benchmark.cases(None))
                calls = []
                context = SimpleNamespace(command=lambda *args, **kwargs: calls.append((args, kwargs)))
                benchmark.run_solver(case, "smoke", Path("/tmp/wiw-work"), "127.0.0.1:4567", context)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1]["runtime"], benchmark.runtime_id)
                self.assertEqual(calls[0][1].get("python", False),
                                 benchmark_type is not WorldInWorldManipulation)


    def test_ignav_official_scope_matches_released_episode_manifest(self):
        benchmark = WorldInWorldIGNav({**RUNTIME})
        case = next(benchmark.cases(None))
        self.assertEqual(benchmark.official_episodes, 144)
        self.assertEqual(case.metadata["official_episodes"], 144)

    def test_each_benchmark_example_plans_with_a_real_i2v_model(self):
        examples = Path(__file__).resolve().parents[2] / "examples" / "world-in-world"
        variables = {
            "WIW_COSMOS_CHECKPOINT": "/models/Cosmos3-Super-Image2Video",
            "WIW_COSMOS_REPO": "/src/cosmos-framework",
            "WIW_COSMOS_ENV": "worldaakit-cosmos3",
            "WIW_COSMOS_WAN_VAE": "/models/Wan-VAE",
            "WIW_COSMOS_AVAE_DIR": "/models/Cosmos-AudioTokenizer",
            "WIW_MODEL_GPUS": "1",
            "WIW_SIM_GPU": "0",
            "WIW_DATA_ROOT": "/data/world-in-world",
            "WIW_HABITAT_SOURCE_ROOT": "/src/world-in-world-repro/src/habitat-lab",
            "WIW_HABITAT_ENV": "worldaakit-world-in-world",
            "WIW_MANIP_ENV": "worldaakit-world-in-world-manip",
            "WIW_MANIP_DATA_ROOT": "/data/world-in-world-manip",
            "WIW_COPPELIASIM_ROOT": "/opt/CoppeliaSim",
            "WIW_VLLM_HOST": "planner:8000",
            "WIW_SAM2_HOST": "sam:6001",
            "WIW_GROUNDING_SAM2_HOST": "grounding:6002",
            "WIW_JUDGE_HOST": "judge:8000",
            "WIW_OUTPUT_ROOT": "/tmp/worldaakit-examples",
        }
        with patch.dict(os.environ, variables):
            registry = Registry.discover(strict=True)
            planner = Planner()
            for short_name in ("ar", "ignav", "aeqa", "manipulation"):
                with self.subTest(benchmark=short_name):
                    config = load_suite(examples / f"{short_name}.yaml")
                    self.assertEqual(len(config.runs), 1)
                    pair = config.runs[0]
                    self.assertEqual(pair.model.id, "cosmos3-super-image2video")
                    self.assertEqual(pair.model.endpoint, "i2v")
                    self.assertEqual(pair.model.options["checkpoint"], variables["WIW_COSMOS_CHECKPOINT"])
                    self.assertEqual(pair.model.parameters["frames"], 81)
                    self.assertEqual(pair.model.parameters["fps"], 24)
                    self.assertEqual(pair.model.parameters["steps"], 10)
                    self.assertEqual(pair.benchmark.id, f"cosmos-world-in-world-{short_name}")
                    self.assertEqual(pair.benchmark.options["data"], variables["WIW_DATA_ROOT"])
                    if short_name == "manipulation":
                        self.assertEqual(pair.benchmark.options["manip_data"],
                                         variables["WIW_MANIP_DATA_ROOT"])
                        self.assertEqual(pair.benchmark.options["environment"],
                                         variables["WIW_MANIP_ENV"])
                        self.assertEqual(pair.benchmark.options["selected_episodes"], {
                            "push_buttons": [[0, 0], [1, 0], [2, 0], [3, 0]]})
                    decision = planner.plan(registry.model(pair.model.id).spec(),
                                            registry.benchmark(pair.benchmark.id).spec())
                    self.assertNotEqual(decision.status, "not_applicable")

    def test_example_runner_plans_each_task_without_starting_a_model(self):
        examples = Path(__file__).resolve().parents[2] / "examples" / "world-in-world"
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                **os.environ,
                "WORLDAAKIT_PYTHON": sys.executable,
                "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
                "WIW_COSMOS_CHECKPOINT": "/models/Cosmos3-Super-Image2Video",
                "WIW_COSMOS_REPO": "/src/cosmos-framework",
                "WIW_COSMOS_ENV": "worldaakit-cosmos3",
                "WIW_COSMOS_WAN_VAE": "/models/Wan-VAE",
                "WIW_COSMOS_AVAE_DIR": "/models/Cosmos-AudioTokenizer",
                "WIW_MODEL_GPUS": "1",
                "WIW_SIM_GPU": "0",
                "WIW_DATA_ROOT": "/data/world-in-world",
                "WIW_HABITAT_SOURCE_ROOT": "/src/world-in-world-repro/src/habitat-lab",
                "WIW_MANIP_DATA_ROOT": "/data/world-in-world-manip",
                "WIW_HABITAT_ENV": "worldaakit-world-in-world",
                "WIW_MANIP_ENV": "worldaakit-world-in-world-manip",
                "WIW_COPPELIASIM_ROOT": "/opt/CoppeliaSim",
                "WIW_VLLM_HOST": "planner:8000",
                "WIW_SAM2_HOST": "sam:6001",
                "WIW_GROUNDING_SAM2_HOST": "grounding:6002",
                "WIW_JUDGE_HOST": "judge:8000",
                "WIW_OUTPUT_ROOT": directory,
            }
            for short_name in ("ar", "ignav", "aeqa", "manipulation"):
                with self.subTest(benchmark=short_name):
                    process = subprocess.run(["bash", str(examples / "run.sh"), short_name, "plan"],
                                             cwd=examples.parents[1], env=environment, text=True,
                                             capture_output=True, timeout=30)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    plan = json.loads(process.stdout)
                    self.assertEqual(plan["cells"][0]["benchmark"],
                                     f"cosmos-world-in-world-{short_name}" if short_name != "manipulation"
                                     else "cosmos-world-in-world-manipulation")
                    self.assertNotEqual(plan["cells"][0]["status"], "not_applicable")

    def test_catalog_binds_image_to_video_models_and_needs_no_model_shim(self):
        registry = Registry.discover(strict=True)
        benchmarks = [item for item in registry.benchmark_ids() if item.startswith("world-in-world")]
        self.assertEqual(benchmarks, ["world-in-world-aeqa", "world-in-world-ar", "world-in-world-ignav",
                                      "world-in-world-manipulation"])
        self.assertFalse([item for item in registry.model_ids() if item.startswith("world-in-world")])
        planner = Planner()
        for benchmark in benchmarks:
            spec = registry.benchmark(benchmark).spec()
            decision = planner.plan(registry.model("wan2.2-ti2v-5b").spec(), spec)
            self.assertNotEqual(decision.status, "not_applicable", benchmark)
            self.assertEqual(decision.binding.endpoint, "i2v")
            self.assertEqual(planner.plan(registry.model("mock").spec(), spec).status, "not_applicable")

    def test_prompts_match_the_pinned_text_conditioned_servers(self):
        self.assertEqual(bridge.prompt_for("navigation", [4, 1, 1, 2, 3, 4, 0]),
                         "Follow this sequence of camera motions: ['forward 0.2m', 'forward 0.2m', "
                         "'turn_left 22.5°', 'turn_right 22.5°', 'stop', 'placeholder'].")
        if np is not None:
            self.assertEqual(bridge.prompt_for("navigation", np.array([4, 1], dtype=np.int64)),
                             "Follow this sequence of camera motions: ['forward 0.2m'].")
        self.assertEqual(bridge.prompt_for("manipulation", "push the red button"),
                         "Follow the instruction to move the robotic arm: push the red button.")
        with self.assertRaisesRegex(ValueError, "zero_shot_text"):
            WorldInWorldManipulation({"wm_condition_mode": "action", "eval_sets": ["push_buttons"]})
        self.assertEqual(bridge.sample_frames(list("abc"), 5), list("abccc"))
        self.assertEqual(bridge.sample_frames(list("abcdefgh"), 3), list("adh"))

    def test_bridge_serves_framed_batches_from_the_model_handle(self):
        if cv2 is None:
            self.skipTest("opencv is needed to write fixture videos")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests = []

            def invoke(request):
                requests.append(request)
                video = root / f"{request.id}.mp4"
                write_video(video, frames=5 if len(requests) == 1 else 20)
                return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                                      request_id=request.id, provenance={"model": "fixture", "version": "1"})

            save_dirs = [str(root / f"PredA-{index}") for index in range(2)]
            for path in save_dirs:
                Path(path).mkdir()
            served = bridge.WorldModelBridge(model_handle(invoke), case=SimpleNamespace(id="episode"),
                                             parameters={"seed": 42}, task_type="navigation",
                                             work_dir=root / "work", frame_size=(32, 24))
            with served:
                reply = framed_roundtrip(served, {
                    "b_action": np.array([[4, 1, 1] + [1] * 11, [4, 2] + [1] * 12], dtype=np.int64),
                    "save_dirs": save_dirs, "request_model_name": WORLD_MODEL_NAME,
                    "b_image": np.full((2, 3, 48, 64), 7, dtype=np.uint8), "return_objects": [True, True]})
                self.assertEqual(reply["save_dirs"], save_dirs)
                self.assertEqual(reply["pred_frames"].shape, (2, 14, 3, 24, 32))
                self.assertEqual(reply["pred_frames"].dtype, np.uint8)
                # Five generated frames are padded with the last one; twenty are subsampled.
                self.assertTrue((reply["pred_frames"][0, 4] == reply["pred_frames"][0, 13]).all())
                self.assertLess(int(reply["pred_frames"][1, 0].mean()), int(reply["pred_frames"][1, 13].mean()))
                # Without b_image the solver's cond_rgb.png is the conditioning frame.
                cv2.imwrite(str(Path(save_dirs[0]) / "cond_rgb.png"), np.zeros((48, 64, 3), dtype=np.uint8))
                reply = framed_roundtrip(served, {
                    "b_action": np.array([[4, 3] + [1] * 12], dtype=np.int64), "save_dirs": save_dirs[:1],
                    "request_model_name": WORLD_MODEL_NAME})
                self.assertEqual(reply["pred_frames"].shape, (1, 14, 3, 24, 32))
            self.assertIsNone(served.error)
            self.assertEqual(served.calls, 3)
            self.assertEqual([request.inputs["prompt"].data for request in requests], [
                "Follow this sequence of camera motions: " + str(["forward 0.2m"] * 13) + ".",
                "Follow this sequence of camera motions: " + str(["turn_left 22.5°"] + ["forward 0.2m"] * 12) + ".",
                "Follow this sequence of camera motions: " + str(["turn_right 22.5°"] + ["forward 0.2m"] * 12) + "."])
            self.assertTrue(all(request.parameters == {"seed": 42} and request.endpoint == "i2v" for request in requests))
            self.assertTrue((root / "work" / "world-model" / "call-000001" / "cond_rgb.png").is_file())
            rows = [json.loads(line) for line in served.log_path.read_text().splitlines()]
            self.assertEqual([row["call"] for row in rows], [1, 2, 3])
            self.assertEqual(rows[0]["request_model_name"], WORLD_MODEL_NAME)
            self.assertEqual(served.model_identity, {"model": "fixture", "version": "1"})

    def test_bridge_failure_closes_the_client_and_is_reported(self):
        if np is None:
            self.skipTest("numpy is needed for the solver payload")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def invoke(request):
                raise RuntimeError("no GPU")

            served = bridge.WorldModelBridge(model_handle(invoke), case=SimpleNamespace(id="episode"),
                                             parameters={}, task_type="navigation", work_dir=root)
            with served:
                with self.assertRaisesRegex(AssertionError, "no GPU"):  # the client only sees EOF
                    framed_roundtrip(served, {
                        "b_action": np.array([[4, 1]], dtype=np.int64), "save_dirs": [str(root)],
                        "b_image": np.zeros((1, 3, 8, 8), dtype=np.uint8), "request_model_name": "x"})
            self.assertIsInstance(served.error, RuntimeError)

    def test_solver_and_evaluator_commands_own_the_protocol_arguments(self):
        ar = WorldInWorldAR({**RUNTIME, "sam2_host": "sam:6001", "limit": 8, "workers": 2,
                             "solver_args": ["--TTS_ratio=0.5"]})
        case = next(ar.cases(None))
        self.assertEqual(case.id, "ar-episodes-0-8")
        self.assertEqual(case.parameters, {"seed": 42})
        argv = ar.solver_command(case, "exp", None, "127.0.0.1:7000")
        self.assertEqual(argv[:3], ["-u", "-m", "downstream.solver_AR"])
        for flag, value in (("--WM_host", "127.0.0.1:7000"), ("--world_model_type", "text"),
                            ("--world_model_name", WORLD_MODEL_NAME), ("--sam2_host", "sam:6001"),
                            ("--episode_index_last", "8"), ("--worker_num", "2")):
            self.assertEqual(argv[argv.index(flag) + 1], value, flag)
        self.assertIn("--use_WM", argv)
        self.assertEqual(argv[-1], "--TTS_ratio=0.5")
        self.assertEqual(ar.evaluator_command("exp"), [str(ENTRY), "--task", "AR", "--exp-id", "exp"])
        with self.assertRaisesRegex(ValueError, "benchmark option"):
            WorldInWorldAR({**RUNTIME, "sam2_host": "s:1", "solver_args": ["--exp_id=old"]})
        with self.assertRaisesRegex(ValueError, "sam2_host"):
            WorldInWorldAR(RUNTIME).solver_command(case, "exp", None, "127.0.0.1:7000")

        aeqa = WorldInWorldAEQA({**RUNTIME, "grounding_sam2_host": "gd:6002", "evaluator_service": "vllm",
                                 "evaluator_host": "judge:8000", "evaluator_model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"})
        argv = aeqa.solver_command(next(aeqa.cases(None)), "exp", None, "127.0.0.1:7000")
        self.assertIn("--defer_official_eval", argv)
        self.assertEqual(argv[argv.index("--grounding_sam2_host") + 1], "gd:6002")
        evaluator = aeqa.evaluator_command("exp")
        self.assertEqual(evaluator[evaluator.index("--service") + 1], "vllm")
        self.assertEqual(evaluator[evaluator.index("--host") + 1], "judge:8000")
        self.assertEqual(evaluator[evaluator.index("--api-key-env") + 1], "OPENAI_API_KEY")
        self.assertNotIn("--openai_key", evaluator)
        with self.assertRaisesRegex(ValueError, "evaluator_service"):
            WorldInWorldAEQA({**RUNTIME, "evaluator_service": "anthropic"})
        self.assertEqual(next(WorldInWorldIGNav(RUNTIME).cases(None)).id, "ignav-episodes-0-all")

    def test_manipulation_runs_the_official_script_with_the_served_world_model(self):
        with self.assertRaisesRegex(ValueError, "eval_sets"):
            WorldInWorldManipulation(RUNTIME)
        with self.assertRaisesRegex(ValueError, "igenex"):
            WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"], "solver_env": "vlm-base"})
        with self.assertRaisesRegex(ValueError, "text-conditioned"):
            WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons"], "wm_condition_mode": "action"})
        benchmark = WorldInWorldManipulation({**RUNTIME, "eval_sets": ["push_buttons", "stack_cups"],
                                              "simulator_root": "/opt/CoppeliaSim", "limit": 8})
        self.assertEqual(benchmark.test_options({"eval_sets": ["push_buttons"]}), {"eval_sets": ["push_buttons"]})
        self.assertEqual(benchmark.test_options({"limit": "12"}), {"limit": 12})
        with self.assertRaisesRegex(ValueError, "limit"):
            benchmark.test_options({"limit": 0})
        case = next(benchmark.cases(None))
        self.assertEqual(case.id, "manipulation-push_buttons+stack_cups")
        argv = benchmark.solver_command(case, "exp", Path("/ws"), "127.0.0.1:7000")
        self.assertEqual(argv[:2], ["bash", "/ws/downstream/world-in-world-manip/scripts/run_manip.sh"])
        self.assertEqual(argv[2:8], ["vlm-igenex", "exp", "Qwen/Qwen2.5-VL-72B-Instruct-AWQ", "1",
                                     "localhost:8000", "127.0.0.1:7000"])
        self.assertIn("eval_sets=[push_buttons,stack_cups]", argv)
        self.assertIn("wm_condition_mode=zero_shot_text", argv)
        environment = benchmark.environment(Path("/ws"))
        self.assertEqual(environment["COPPELIASIM_ROOT"], "/opt/CoppeliaSim")
        self.assertTrue(environment["PYTHONPATH"].startswith("/ws/downstream/world-in-world-manip"))
        self.assertEqual(benchmark.state_dir("exp", Path("/ws")).parts[-5:],
                         ("running", "vlm-igenex", "rlbench", "Qwen2.5-VL-72B-Instruct-AWQ", "exp"))

    def test_ignav_unpacks_goal_images_only_in_the_run_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "original-data"
            episodes = data / "WIW_datasets" / "eval_datasets" / "IGNav"
            episodes.mkdir(parents=True)
            (episodes / "igdataset_goal_imgs.zip").write_bytes(b"fixture zip")
            (episodes / "episodes_IGNav.json.gz").write_bytes(b"fixture episodes")
            (data / "scene_datasets" / "hm3d" / "val").mkdir(parents=True)
            workspace = root / "run" / "backend" / "world-in-world"
            workspace.mkdir(parents=True)
            benchmark = WorldInWorldIGNav({**RUNTIME, "data": str(data)})

            with patch.object(benchmark, "source_view", return_value=workspace):
                benchmark.materialize(SimpleNamespace(work_dir=root / "run"))

            run_episodes = workspace / "data" / "WIW_datasets" / "eval_datasets" / "IGNav"
            self.assertFalse((workspace / "data").is_symlink())
            self.assertEqual((run_episodes / "igdataset_goal_imgs.zip").read_bytes(), b"fixture zip")
            self.assertTrue((workspace / "data" / "scene_datasets" / "hm3d" / "val").is_dir())
            (run_episodes / "goal_imgs_unzipped").mkdir()
            self.assertFalse((episodes / "goal_imgs_unzipped").exists())

    def test_evaluator_entry_scores_all_ar_episodes_and_keeps_the_key_out_of_argv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "downstream").mkdir()
            (root / "downstream" / "__init__.py").write_text("")
            (root / "downstream" / "evaluator.py").write_text(textwrap.dedent('''
                class Evaluator:
                    def __init__(self, scorer_args, saver_args, blind_result_path="", dataset_args=None):
                        print(repr((saver_args["task"], dataset_args, scorer_args["openai_key"],
                                    scorer_args["openai_base_url"], bool(blind_result_path))))
                    def run(self): pass
            '''))

            def run(arguments, **environment):
                return subprocess.run([sys.executable, str(ENTRY), *arguments], cwd=root, text=True,
                                      capture_output=True, env={"PATH": "/usr/bin:/bin", **environment})

            self.assertEqual(run(["--task", "AR", "--exp-id", "x"]).stdout.strip(),
                             "('AR', None, 'XXXXX', 'https://api.openai.com/v1', False)")
            self.assertEqual(run(["--task", "IGNav", "--exp-id", "x"]).stdout.strip(),
                             "('IGNav', '144', 'XXXXX', 'https://api.openai.com/v1', False)")
            scored = run(["--task", "AEQA", "--exp-id", "x", "--api-key-env", "WIW_KEY"], WIW_KEY="s3cret")
            self.assertEqual(scored.stdout.strip(), "('AEQA', '184', 's3cret', 'https://api.openai.com/v1', True)")
            missing = run(["--task", "AEQA", "--exp-id", "x", "--api-key-env", "WIW_KEY"])
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("WIW_KEY", missing.stderr)
            local = run(["--task", "AEQA", "--exp-id", "x", "--service", "vllm", "--host", "j:8000", "--model", "q"])
            self.assertEqual(local.stdout.strip(), "('AEQA', '184', 'XXXXX', 'http://j:8000/v1', True)")

    def test_results_require_summary_and_evidence_to_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            for index in range(2):
                episode = state / "scene" / f"E00{index}"
                (episode / "A000").mkdir(parents=True)
                (episode / "metrics.jsonl").write_text('{"pred": "chair", "traj_len": 1}')
                (episode / "A000" / "planner_next-1.json").write_text("{}")
            manifest = results.episode_manifest(state)
            self.assertEqual(len(manifest), 2)
            self.assertEqual(len(manifest[0]["steps"]), 1)
            record = {"summary": {"total_size": 1, "correct": 1, "accuracy": 1.0, "mean_traj_len": 1},
                      "details": {"a": {"score": 1, "traj_len": 1}}}
            with self.assertRaisesRegex(ValueError, "covers 1 episodes but 2"):
                results.check_navigation_summary(record, manifest, "AR")
            record["summary"]["total_size"] = 2
            with self.assertRaisesRegex(ValueError, "details cover 1 of 2"):
                results.check_navigation_summary(record, manifest, "AR")
            record["details"]["b"] = {"score": 0, "traj_len": 3, "QA": {"pred": "x", "gt": "y"}}
            results.check_navigation_summary(record, manifest, "AR")
            with self.assertRaisesRegex(ValueError, "missing"):
                results.metrics(record, ("total_size", "sr"), "AR")
            self.assertEqual(results.metrics(record, ("total_size", "accuracy"), "AR"), {"total_size": 2, "accuracy": 1.0})
            self.assertEqual(results.samples(record, "AR")[1], {"episode": "b", "score": 0, "traj_len": 3, "pred": "x", "gt": "y"})
            with self.assertRaisesRegex(RuntimeError, "no per-episode evidence"):
                results.episode_manifest(state / "empty")

    def test_evaluate_reads_the_official_summary_and_records_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WorldInWorldAR({**RUNTIME, "sam2_host": "s:1", "limit": 8})
            case = next(benchmark.cases(None))
            details = {f"e{index}": {"score": index % 2, "traj_len": 2} for index in range(8)}
            summary = root / "metrics.jsonl"
            write_json(summary, {"summary": {"total_size": 8, "correct": 4, "accuracy": 0.5, "mean_traj_len": 2.0},
                                 "details": details})
            episodes = root / "episodes.json"
            write_json(episodes, {"episodes": []})
            prediction = ArtifactBundle(case.id, {"summary": Artifact.file("core.json", summary),
                                                  "episodes": Artifact.file("core.json", episodes)},
                                        provenance={"world_model": {"model": "wan2.2-ti2v-5b"}, "world_model_calls": 40,
                                                    "parameters": {"seed": 42}, "frame_size": [480, 480]})
            result = benchmark.evaluate((case,), (prediction,), None)
            self.assertEqual(result.metrics["accuracy"], 0.5)
            self.assertAlmostEqual(result.metrics["coverage"], 8 / 551)
            self.assertFalse(result.metadata["protocol_complete"])
            self.assertEqual(result.metadata["claim_level"], "diagnostic")
            self.assertEqual(result.metadata["world_model"], {"model": "wan2.2-ti2v-5b"})
            self.assertEqual(result.metadata["instruments"]["planner_model"], "Qwen/Qwen2.5-VL-72B-Instruct-AWQ")
            self.assertEqual(len(result.samples), 8)
            with self.assertRaisesRegex(ValueError, "one completed solver run"):
                benchmark.evaluate((case,), (prediction, prediction), None)

    def test_runner_serves_the_model_to_the_solver_and_scores_the_official_summary(self):
        if cv2 is None:
            self.skipTest("opencv is needed to write fixture videos")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, data = fake_source(root)
            registry = Registry()
            registry.register_model(FakeWorldModel, source="fixture")
            registry.register_benchmark(FixtureAR, source="fixture")
            options = {**RUNTIME, "sam2_host": "sam:6001", "data": str(data), "limit": 2, "frame_size": [32, 24]}

            def runner():
                return EvaluationRunner(model=FakeWorldModel.id, benchmark=FixtureAR.id, registry=registry,
                                        benchmark_options=options, output_dir=root / "runs")

            pinned = ("source-world-in-world", source, {"kind": "core", "paths": [str(source)]})
            with patch("worldaakit.runtime.source_requirement", return_value=pinned):
                self.assertTrue(runner().setup()["ready"])
                scorecard = runner().run()
                self.assertTrue(scorecard["success"], scorecard["stages"])
                self.assertEqual(scorecard["metrics"]["total_size"], 2)
                self.assertAlmostEqual(scorecard["metrics"]["coverage"], 2 / 551)
                # The solver got the protocol arguments and the served world model answered it.
                states = next((root / "runs").glob("*/rollouts/*/lane-00/backend/world-in-world/downstream/states/AR_*"))
                argv = read_json(states / "solver-argv.json")
                self.assertEqual(argv["args"]["world_model_name"], WORLD_MODEL_NAME)
                self.assertEqual(argv["args"]["episode_index_last"], 2)
                self.assertEqual(argv["frames"], [2, 14, 3, 24, 32])
                # AR was scored over every episode the solver ran, with no scorer key.
                official = read_json(states / "metrics.jsonl")
                self.assertIsNone(official["dataset_args"])
                self.assertEqual(official["openai_key"], "XXXXX")
                # The world model saw the pinned prompts and the benchmark's generation suggestion.
                events = [json.loads(line) for line in
                          next((root / "runs").glob("*/world-model-events.jsonl")).read_text().splitlines()]
                self.assertEqual([event["prompt"] for event in events], [
                    "Follow this sequence of camera motions: " + str(["forward 0.2m"] * 13) + ".",
                    "Follow this sequence of camera motions: " + str(["turn_left 22.5°"] * 2 + ["forward 0.2m"] * 11) + "."])
                self.assertEqual(events[0]["parameters"], {"seed": 42, "frames": 5})
                result = read_json(next((root / "runs").glob("*/result.json")))
                self.assertEqual(result["metadata"]["world_model"], {"model": FakeWorldModel.id})
                self.assertEqual(result["metadata"]["world_model_calls"], 2)
                self.assertFalse(result["metadata"]["protocol_complete"])
                self.assertEqual(len(result["samples"]), 2)
                calls = read_json(Path(result["artifacts"]["world_model_calls"]["uri"]))
                self.assertEqual([row["call"] for row in calls], [1, 2])
                # A second run reuses the completed rollout instead of serving the model again.
                again = runner().run()
                self.assertTrue(again["success"])
                self.assertEqual(again["stages"]["predict"]["status"], "cached")
                self.assertEqual(len(list((root / "runs").glob("*/world-model-events.jsonl"))), 1)


BLOCKED_DISCOVERY = textwrap.dedent(
    """
    import importlib.abc
    import sys

    class _BlockNumpy(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("numpy is blocked by WorldInWorldDiscoveryTest")
            return None

    sys.meta_path.insert(0, _BlockNumpy())

    from worldaakit.registry import Registry

    ids = set(Registry.discover(strict=True).benchmark_ids())
    expected = {
        "world-in-world-ar",
        "world-in-world-ignav",
        "world-in-world-aeqa",
        "world-in-world-manipulation",
        "matrix-world-in-world-ar",
        "matrix-world-in-world-manipulation",
        "wan-world-in-world-ar",
        "wan-world-in-world-manipulation",
    }
    missing = expected - ids
    assert not missing, f"benchmarks lost without numpy: {sorted(missing)}"
    print("ok")
    """
)


class WorldInWorldDiscoveryTest(unittest.TestCase):
    """World-in-World benchmark discovery must not require optional numerical runtimes."""

    def test_t1_entries_own_their_services(self):
        registry = Registry.discover(strict=True)
        ar = registry.benchmark("world-in-world-ar")
        aeqa = registry.benchmark("world-in-world-aeqa")
        self.assertEqual(ar.__module__.split(".")[-1], "world_in_world_ar")
        self.assertEqual(aeqa.__module__.split(".")[-1], "world_in_world_aeqa")
        self.assertIn("sam2_host", ar.option_schema())
        self.assertNotIn("evaluator_host", ar.option_schema())
        self.assertIn("grounding_sam2_host", aeqa.option_schema())
        self.assertNotIn("sam2_host", aeqa.option_schema())

    def test_world_in_world_benchmarks_discover_without_numpy_installed(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [os.path.join(root, "src"), env.get("PYTHONPATH")])
        )
        completed = subprocess.run(
            [sys.executable, "-c", BLOCKED_DISCOVERY],
            capture_output=True, text=True, env=env, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertIn("ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
