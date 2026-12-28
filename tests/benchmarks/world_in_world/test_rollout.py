"""Run an AR episode against a local fixture solver."""
from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from worldaakit import ModelAdapter
from worldaakit.benchmarks.world_in_world import (
    PIN,
    WORLD_MODEL_NAME,
)
from worldaakit.benchmarks.world_in_world_ar import WorldInWorldAR
from worldaakit.io import digest_file, read_json, write_json
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner

from .support import RUNTIME, cv2, write_video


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


class RolloutTest(unittest.TestCase):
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
