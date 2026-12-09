"""Matrix × WiW Manipulation keeps the historical prompt-proxy request."""

import numpy as np
import unittest
import os
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class MatrixManipulationBridgeTests(unittest.TestCase):
    def test_matrix_manipulation_example_plans_only_the_two_fixed_native_pairs(self):
        from worldaakit._engine.planner import Planner
        from worldaakit.registry import Registry
        from worldaakit.suite import load_suite

        examples = __import__("pathlib").Path(__file__).resolve().parents[2] / "examples" / "world-in-world"
        variables = {
            "WIW_MATRIX_RUNTIME": "/models/matrix-runtime",
            "WIW_MATRIX_CHECKPOINT": "/models/first-person.safetensors",
            "WIW_MATRIX_WAN_DIR": "/models/Wan2.2-TI2V-5B",
            "WIW_MATRIX_DA3_DIR": "/models/DA3NESTED-GIANT-LARGE-1.1",
            "WIW_MATRIX_ENV": "matrix-python",
            "WIW_MODEL_GPUS": "0,1,2,3,4,5",
            "WIW_SIM_GPU": "7",
            "WIW_DATA_ROOT": "/data/world-in-world",
            "WIW_MANIP_DATA_ROOT": "/data/rlbench",
            "WIW_MANIP_ENV": "wiw-manip-python39",
            "WIW_VLLM_HOST": "127.0.0.1:8016",
            "WIW_COPPELIASIM_ROOT": "/sim/CoppeliaSim",
            "WIW_OUTPUT_ROOT": "/tmp/matrix-manip-smoke",
        }
        with patch.dict(os.environ, variables):
            suite = load_suite(examples / "matrix-manipulation.yaml")

        pair = suite.runs[0]
        self.assertEqual(pair.model.id, "matrix-game-3.5-base")
        self.assertEqual(pair.model.endpoint, "camera")
        self.assertEqual(pair.benchmark.id, "matrix-world-in-world-manipulation")
        self.assertEqual(pair.benchmark.options["gpu"], "7")
        adapter_type = Registry.discover(strict=True).benchmark(pair.benchmark.id)
        adapter = adapter_type(pair.benchmark.options)
        self.assertEqual(adapter.environment(Path("/tmp/matrix-manip-test"))["CUDA_VISIBLE_DEVICES"], "7")
        self.assertEqual(pair.benchmark.options["selected_episodes"], {
            "slide_block_to_color_target": [[0, 0], [0, 1]],
        })
        decision = Planner().plan(Registry.discover(strict=True).model(pair.model.id).spec(),
                                  Registry.discover(strict=True).benchmark(pair.benchmark.id).spec())
        self.assertNotEqual(decision.status, "not_applicable")

    def test_matrix_manipulation_is_registered_and_preserves_native_subset_route(self):
        from worldaakit.protocols import CAMERA_TO_VIDEO
        from worldaakit.registry import Registry

        registry = Registry.discover(strict=True)
        adapter_type = registry.benchmark("matrix-world-in-world-manipulation")
        adapter = adapter_type({
            "workers": 1,
            "eval_sets": ["slide_block_to_color_target"],
            "selected_episodes": {"slide_block_to_color_target": [[0, 0], [0, 1]]},
            "solver_env": "vlm-igenex",
            "vllm_hosts": ["127.0.0.1:8016"],
        })

        case = next(adapter.cases(None))
        exp_id = adapter.exp_id_for_case(case)
        command = adapter.solver_command(case, exp_id, "/tmp/native-source", "127.0.0.1:6030")

        self.assertEqual(adapter.spec().protocol, CAMERA_TO_VIDEO.name)
        self.assertEqual(adapter.inputs["camera"].type_id, "control.camera_trajectory")
        self.assertEqual(case.parameters, {"seed": 3407, "steps": 25, "cfg_scale": 5.0})
        self.assertEqual(case.metadata["selected_episodes"], {
            "slide_block_to_color_target": [[0, 0], [0, 1]],
        })
        self.assertIn("_matrix_game_35", exp_id)
        self.assertIn("+selected_episodes={slide_block_to_color_target:[[0,0],[0,1]]}", command)
        self.assertIn("wm_condition_mode=zero_shot_text", command)

    def test_manipulation_runtime_declares_the_fixed_pyrep_submodule(self):
        from worldaakit.benchmarks.world_in_world import WorldInWorldManipulation
        from worldaakit.runtime import compile_runtime

        adapter = WorldInWorldManipulation({
            "environment": "wiw-repro-manip",
            "eval_sets": ["slide_block_to_color_target"],
            "selected_episodes": {"slide_block_to_color_target": [[0, 0]]},
        })
        compiled = compile_runtime(adapter)
        source = next(value for value in compiled.requirements.values() if value.get("kind") == "git")
        pyrep = source["submodules"]["downstream/world-in-world-manip/wiw_manip/envs/PyRep"]
        self.assertEqual(pyrep["url"], "https://github.com/stepjam/PyRep.git")
        self.assertEqual(pyrep["revision"], "8f420be8064b1970aae18a9cfbc978dfb15747ef")

    # NOTE(移植): 本分支没有 pyrep_root option —— PyRep 的 _sim_cffi.abi3.so 由
    # 源码缓存补丁（.persist/bin/wiw_fix_pyrep_so.sh）带进 run 视图，
    # 因此 adapters 分支的 "prefers existing compiled PyRep checkout" 用例在此不适用。

    def test_proxy_preserves_the_historical_prompt_and_static_camera(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_manip_bridge import (
            build_static_camera_arrays,
            manipulation_prompt,
        )

        trajectory = [[0.1 * step, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0, 1.0] for step in range(14)]
        control = {
            "instruction": "slide the block to the target",
            "wiw_pose_targets": trajectory,
            "protocol": "PROMPT_CONDITIONED_PROXY",
        }
        context = {
            "task": "manip",
            "task_instruction": "slide the block to the target",
            "candidate_trajectory": trajectory,
            "candidate_id": "variation0/episode0/candidate0",
            "embodiment_id": "franka_panda_parallel_gripper",
        }

        prompt, provenance = manipulation_prompt(control, context)
        self.assertEqual(prompt, (
            "Predict a plausible future visual sequence from the current robot-camera observation "
            "that illustrates this high-level manipulation plan: slide the block to the target. "
            "Preserve the objects, scene, and robot embodiment. This is a text-conditioned "
            "proxy prediction, not an exact trajectory-conditioned simulation."
        ))
        self.assertEqual(provenance["protocol"], "PROMPT_CONDITIONED_PROXY")
        self.assertEqual(provenance["candidate_trajectory"], trajectory)
        self.assertEqual(provenance["trajectory_shape"], [14, 8])

        poses, intrinsics = build_static_camera_arrays(width=384, height=384)
        self.assertEqual(poses.shape, (85, 4, 4))
        self.assertEqual(intrinsics.shape, (85, 4))
        self.assertTrue(np.allclose(poses, np.repeat(np.eye(4, dtype=np.float32)[None], 85, axis=0)))
        self.assertTrue(np.allclose(intrinsics, np.tile([384.0, 384.0, 192.0, 192.0], (85, 1))))


    def test_proxy_rejects_nonhistorical_requests(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_manip_bridge import manipulation_prompt

        context = {"task": "manip", "candidate_trajectory": [[0.0] * 8 for _ in range(14)]}
        with self.assertRaisesRegex(ValueError, "PROMPT_CONDITIONED_PROXY"):
            manipulation_prompt({"instruction": "move", "protocol": "action-conditioned"}, context)

        control = {"instruction": "move", "protocol": "PROMPT_CONDITIONED_PROXY",
                   "wiw_pose_targets": [[0.0] * 8 for _ in range(13)]}
        with self.assertRaisesRegex(ValueError, r"\[14, 8\]"):
            manipulation_prompt(control, {"task": "manip", "candidate_trajectory": control["wiw_pose_targets"]})

    def test_socket_proxy_calls_typed_matrix_model_and_logs_real_camera_digest(self):
        from worldaakit.contracts import Artifact, ArtifactBundle, Endpoint
        from worldaakit.protocols import CAMERA_TO_VIDEO
        from worldaakit.benchmarks._backends.world_in_world.matrix_manip_bridge import (
            MatrixManipulationWorldModelBridge,
        )

        trajectory = [[float(i), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0] for i in range(14)]
        control = {"instruction": "slide the block", "wiw_pose_targets": trajectory,
                   "protocol": "PROMPT_CONDITIONED_PROXY"}
        context = {"task": "manip", "candidate_id": "candidate-0",
                   "task_instruction": "slide the block", "candidate_trajectory": trajectory,
                   "embodiment_id": "franka_panda_parallel_gripper"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_dir = root / "episode" / "A000"
            save_dir.mkdir(parents=True)
            video = root / "native.mp4"
            video.write_bytes(b"test-video")
            requests = []

            def invoke(request):
                requests.append(request)
                return ArtifactBundle(request.case_id,
                                      {"video": Artifact.file("core.video", video)},
                                      request_id=request.id,
                                      provenance={"model": "matrix-game-3.5-base"})

            model = SimpleNamespace(
                binding=SimpleNamespace(inputs={"image": "image", "prompt": "prompt", "camera": "camera"},
                                        outputs={"video": "video"}),
                endpoint=Endpoint.from_value(CAMERA_TO_VIDEO, id="camera"),
                invoke=invoke,
            )
            bridge = MatrixManipulationWorldModelBridge(
                model, case=SimpleNamespace(id="manip-smoke"),
                parameters={"seed": 3407, "steps": 25, "cfg_scale": 5.0},
                task_type="manipulation", work_dir=root,
            )
            with patch("worldaakit.benchmarks._backends.world_in_world.matrix_bridge.read_video_frames",
                       return_value=[np.zeros((704, 1280, 3), dtype=np.uint8)] * 85), \
                    patch("worldaakit.benchmarks._backends.world_in_world.matrix_bridge.matrix_video_to_solver_frames",
                          return_value=np.zeros((14, 3, 480, 480), dtype=np.uint8)):
                response = bridge.handle({
                    "request_model_name": "matrix_game_35",
                    "b_action": [control], "save_dirs": [str(save_dir)],
                    "b_image": np.zeros((1, 3, 384, 384), dtype=np.uint8),
                    "prediction_context": [context],
                })

            self.assertEqual(response["pred_frames"].shape, (1, 14, 3, 480, 480))
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0].inputs["prompt"].data,
                             "Predict a plausible future visual sequence from the current robot-camera observation "
                             "that illustrates this high-level manipulation plan: slide the block. Preserve the "
                             "objects, scene, and robot embodiment. This is a text-conditioned proxy prediction, "
                             "not an exact trajectory-conditioned simulation.")
            saved = requests[0].inputs["camera"].data
            self.assertEqual(np.shape(saved["extrinsics_c2w"]), (85, 4, 4))
            self.assertEqual(np.shape(saved["intrinsics"]), (85, 4))
            record = json.loads(bridge._proxy_log.read_text(encoding="utf-8"))
            camera = Path(record["camera_path"])
            self.assertEqual(record["camera_sha256"], hashlib.sha256(camera.read_bytes()).hexdigest())
