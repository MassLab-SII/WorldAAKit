"""Adapter-owned A-EQA socket seam for the historical Wan question-aware prompt.

The pinned solver and evaluator stay untouched. Only the context that the old
reproduction attached immediately around candidate imagination is forwarded.
"""

from __future__ import annotations

import os


def aeqa_solver_class():
    from downstream.solver_AEQA import AEQASolver
    from downstream.utils.worker_manager import check_inputdict, read_framed, write_framed

    class WanAEQASolver(AEQASolver):
        def _highlevel_planning_imagine(self, datum, ith_action, st):
            plan = super()._highlevel_planning_imagine(datum, ith_action, st)
            self._wan_plan_control = plan
            return plan

        def imagine_by_model_type(self, datum, st, ith_action, *arguments, **kwargs):
            self._wan_prediction_context = {
                "task": "aeqa", "question_id": str(datum["question_id"]),
                "question": datum["question"],
                "scene_id": os.path.basename(datum["scene_id"]).split(".")[0],
                "original_plan_control": self._wan_plan_control,
            }
            try:
                return super().imagine_by_model_type(datum, st, ith_action, *arguments, **kwargs)
            finally:
                self._wan_prediction_context = None
                self._wan_plan_control = None

        def send_batch_to_server(self, batch_actions, save_dirs, batch_images=None):
            context = getattr(self, "_wan_prediction_context", None)
            if context is None:
                raise ValueError("Wan A-EQA candidate request has no question context")
            directories = [os.path.abspath(value) for value in save_dirs]
            payload = {"b_action": batch_actions.numpy(), "save_dirs": directories,
                       "request_model_name": self.args.world_model_name,
                       "prediction_context": [context for _ in directories]}
            if batch_images is not None:
                payload["b_image"] = batch_images.numpy()
            if self.WM_remote_mode:
                payload["return_objects"] = [True] * len(directories)
            check_inputdict(payload)
            write_framed(self.igenex_sock, payload)
            return read_framed(self.igenex_sock)

    return WanAEQASolver


def main():
    from downstream.solver_base import build_common_arg_parser, launch_multiprocessing
    from downstream.repro_cli import add_episode_range_args
    from downstream import solver_AEQA

    parser = build_common_arg_parser()
    parser.add_argument("--eval_model", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--grounding_sam2_host", default="127.0.0.1:6002")
    parser.add_argument("--enable_hist_planner", type=bool, default=False)
    parser.add_argument("--enable_hist_answerer", type=bool, default=False)
    parser.add_argument("--subset_size", type=int, default=184)
    add_episode_range_args(parser)
    parser.add_argument("--defer_official_eval", action="store_true")
    args, _ = parser.parse_known_args()
    if args.worker_num != 1:
        raise ValueError("Wan A-EQA context forwarding requires one solver worker")
    solver_AEQA.AEQASolver = aeqa_solver_class()
    launch_multiprocessing(args, solver_AEQA.run_solver_process)


if __name__ == "__main__":
    main()
