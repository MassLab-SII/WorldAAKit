"""Adapter-owned Matrix camera seam around the pinned WiW solver classes.

Run this script in the pinned World-in-World environment. It subclasses the
official solvers, replacing only candidate imagination; episode decisions,
termination, SAM2 processing and evaluator remain in the official classes.
The model is reached exclusively through the WorldAAKit camera bridge.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import pickle
import struct
from pathlib import Path

import numpy as np

from matrix_camera import candidate_camera


@contextmanager
def match_cubemap_projection_size(projection_module, sensor_size):
    """Keep Habitat's cubemap projection grid aligned with the sensor size.

    The native Matrix AR path uses 256px cubemap sensors. Habitat's projection
    helper has a separately defaulted input size, so changing only simulator
    sensor specs leaves the depth z-factor at 512px and crashes on first frame.
    Scope this adapter-side override to simulator construction; don't alter the
    pinned Habitat/World-in-World sources or global defaults permanently.
    """
    original = projection_module.get_cubemap_projections

    def sized_projections(img_h=sensor_size, img_w=sensor_size):
        return original(sensor_size, sensor_size)

    projection_module.get_cubemap_projections = sized_projections
    try:
        yield
    finally:
        projection_module.get_cubemap_projections = original


def _receive(sock):
    def exact(size):
        data = bytearray()
        while len(data) < size:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise EOFError("Matrix world-model bridge closed during a candidate rollout")
            data.extend(chunk)
        return bytes(data)

    return pickle.loads(exact(struct.unpack(">I", exact(4))[0]))


def send_matrix_request(solver, *, actions, save_dirs, images, cameras, prompts):
    """Pass task-owned camera artifacts over the solver's framed socket."""
    solver.connect_to_WM_server()
    payload = {"b_action": np.asarray(actions, dtype=np.int64),
               "save_dirs": [str(Path(directory).resolve()) for directory in save_dirs],
               "b_image": np.asarray(images, dtype=np.uint8),
               "camera_paths": list(cameras), "prompts": list(prompts),
               "request_model_name": solver.args.world_model_name}
    wire = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    solver.igenex_sock.sendall(struct.pack(">I", len(wire)) + wire)
    return _receive(solver.igenex_sock)


def _infer_candidates(solver, datum, sim, st, ith_action, init_turn_degrees,
                      prior_action_ids, origin_action_ids, init_rotate_type, *, task):
    from PIL import Image
    import torch
    from downstream.api_models import process_b_action_nav
    from habitat_data.equi2cube import convert_equi2per

    expected_rotate = "by_degrees" if task == "ar" else "by_shift"
    if init_rotate_type != expected_rotate:
        raise ValueError(f"Matrix {task} requires {expected_rotate} candidate orientation")
    save_root = solver.saver.get_action_path_pref(datum, ith_action)
    _, candidate_ids, _, image_tensors, save_dirs = solver._prepare_common_data(
        st.fetch_current_state_obs("rgb"), init_turn_degrees, prior_action_ids,
        save_root, init_rotate_type)
    perspective = convert_equi2per(torch.cat(image_tensors, dim=0),
                                   w_pers=480, h_pers=480, fov_x=solver.obs_hfov)
    cameras, prompts, actions, images = [], [], [], []
    for index, (candidate_id, directory) in enumerate(zip(candidate_ids, save_dirs)):
        target = Path(directory).resolve()
        target.mkdir(parents=True, exist_ok=True)
        anchor = perspective[index, :3].permute(1, 2, 0).cpu().numpy()
        camera, intrinsics, trace = candidate_camera(
            sim, origin_action_ids[candidate_id], prior_action_ids[candidate_id],
            anchor_image=anchor, hfov_degrees=solver.obs_hfov, task=task)
        image_path, camera_path = target / "matrix_anchor.png", target / "matrix_camera.npz"
        Image.fromarray(anchor).save(image_path)
        np.savez_compressed(camera_path, extrinsics_c2w=camera, intrinsics=intrinsics)
        (target / "matrix_camera_trace.json").write_text(json.dumps(trace, indent=2))
        prompt = process_b_action_nav([[4] + trace["future_action_ids"]])[0]
        (target / "matrix_prompt.txt").write_text(prompt + "\n")
        cameras.append(str(camera_path))
        prompts.append(prompt)
        actions.append([4] + trace["future_action_ids"])
        images.append(anchor.transpose(2, 0, 1))
    return send_matrix_request(solver, actions=actions, save_dirs=save_dirs, images=images,
                               cameras=cameras, prompts=prompts)


def _ar_solver_class():
    from downstream.solver_AR import ARSolver
    class MatrixARSolver(ARSolver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Historical Matrix AR seeded each planner/answerer request at 3407.
            for vlm in (self.planner, self.answerer, self.planner_N_action):
                create = vlm.client.chat.completions.create

                def seeded_create(*a, _create=create, **kw):
                    kw["extra_body"] = dict(kw.get("extra_body") or {}, seed=3407)
                    kw.pop("max_tokens", None)
                    return _create(*a, **kw)

                vlm.client.chat.completions.create = seeded_create

        def get_simulator(self, scene_id, enable_depth=True, enable_semantic=True):
            from downstream import simulator
            projection_module = importlib.import_module(
                "habitat_baselines.common.obs_transformers"
            )
            keys = ("sensor_height_cubemap", "sensor_width_cubemap")
            previous = {key: simulator.default_settings[key] for key in keys}
            try:
                simulator.default_settings.update({key: 256 for key in keys})
                with match_cubemap_projection_size(projection_module, 256):
                    return super().get_simulator(scene_id, enable_depth, enable_semantic)
            finally:
                simulator.default_settings.update(previous)

        def get_merged_preds(self, prior_action_ids, rgbs_w_bbox, init_rgbs, init_turn_actions):
            frames = [None if item is not None and len(item) == 0 else item for item in rgbs_w_bbox]
            return super().get_merged_preds(prior_action_ids, frames, init_rgbs, init_turn_actions)

        def imagine_by_model_type(self, datum, sim, st, position, rotation, ith_action,
                                  init_turn_degrees, prior_action_ids, origin_action_ids,
                                  init_rotate_type):
            output = _infer_candidates(self, datum, sim, st, ith_action, init_turn_degrees,
                                       prior_action_ids, origin_action_ids, init_rotate_type, task="ar")
            return self.prepare_gt_bbox_coord(position, rotation, datum, sim, output,
                                              rotate_degrees=init_turn_degrees)

    return MatrixARSolver


def _ignav_solver_class():
    from downstream.solver_IGNav import IGSolver

    class MatrixIGNavSolver(IGSolver):
        def forward_with_WM(self, datum, sim, st, position, rotation, ith_action):
            self._matrix_sim = sim
            return super().forward_with_WM(datum, sim, st, position, rotation, ith_action)

        def imagine_by_model_type(self, datum, st, ith_action, init_turn_degrees,
                                  prior_action_ids, origin_action_ids, init_rotate_type):
            return _infer_candidates(self, datum, self._matrix_sim, st, ith_action,
                                     init_turn_degrees, prior_action_ids, origin_action_ids,
                                     init_rotate_type, task="ignav")

    return MatrixIGNavSolver


def _aeqa_solver_class():
    from downstream.solver_AEQA import AEQASolver

    class MatrixAEQASolver(AEQASolver):
        def inference_aeqa(self, datum, sim):
            self._matrix_sim = sim
            return super().inference_aeqa(datum, sim)

        def imagine_by_model_type(self, datum, st, ith_action, init_turn_degrees,
                                  prior_action_ids, origin_action_ids, init_rotate_type):
            return _infer_candidates(self, datum, self._matrix_sim, st, ith_action,
                                     init_turn_degrees, prior_action_ids, origin_action_ids,
                                     init_rotate_type, task="aeqa")

    return MatrixAEQASolver


def main():
    from downstream.solver_base import build_common_arg_parser, launch_multiprocessing
    from downstream.repro_cli import add_episode_range_args
    import importlib

    parser = build_common_arg_parser()
    parser.add_argument("--task", required=True, choices=("AR", "IGNav", "AEQA"))
    parser.add_argument("--use_heur", action="store_true")
    parser.add_argument("--TTS_ratio", type=float, default=1.0)
    parser.add_argument("--use_LPIPS_reward", action="store_true")
    parser.add_argument("--eval_model", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--grounding_sam2_host", default="127.0.0.1:6002")
    parser.add_argument("--enable_hist_planner", type=bool, default=False)
    parser.add_argument("--enable_hist_answerer", type=bool, default=False)
    parser.add_argument("--subset_size", type=int, default=184)
    parser.add_argument("--defer_official_eval", action="store_true")
    add_episode_range_args(parser)
    args, unused = parser.parse_known_args()
    if args.worker_num != 1:
        raise ValueError("Matrix camera solver entry requires one worker")
    if args.task == "AR":
        args.vlm_input_format = "image"
    module_name, class_name, adapter = {
        "AR": ("solver_AR", "ARSolver", _ar_solver_class),
        "IGNav": ("solver_IGNav", "IGSolver", _ignav_solver_class),
        "AEQA": ("solver_AEQA", "AEQASolver", _aeqa_solver_class),
    }[args.task]
    module = importlib.import_module("downstream." + module_name)
    setattr(module, class_name, adapter())
    launch_multiprocessing(args, module.run_solver_process)


if __name__ == "__main__":
    main()
