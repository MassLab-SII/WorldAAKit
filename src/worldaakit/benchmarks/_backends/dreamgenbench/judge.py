"""Official DreamGen prompts, frame sampling and verdicts, driven through Roles."""
from __future__ import annotations

import ast
import math
from pathlib import Path

from worldaakit.io import write_json
from .physics_judge import VideoConPhysics
from .qwen_judge import DreamGenQwenJudge

SCORERS = {
    "judge": (
        (DreamGenQwenJudge, "default", ('text', 'sampling_state')),
    ),
    "physics_judge": (
        (VideoConPhysics, "default", ('probabilities', 'tables')),
    ),
}


def prompt(repo, kind, instruction, zeroshot):
    filename = "eval_sr_qwen_whole.py" if kind == "instruction" else "eval_qwen_pa.py"
    path = Path(repo) / "dreamgenbench" / filename
    function = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
    if kind == "instruction":
        node = next(node for node in ast.walk(function)
                    if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                    and node.test.id == "zeroshot")
    else:
        node = next(node for node in ast.walk(function)
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "user_text")
    namespace = {"prompt": instruction, "zeroshot": zeroshot}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["user_text"]


def prepare_frames(payload):
    """Execute the released Decord/OpenCV sampler in the benchmark Runtime."""
    import cv2
    import numpy as np
    from decord import VideoReader, cpu
    from PIL import Image

    source = Path(payload["repo"]) / "dreamgenbench/utils.py"
    function = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "sample_video_frames")
    namespace = {"cv2": cv2, "np": np, "VideoReader": VideoReader, "cpu": cpu}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    frames = namespace["sample_video_frames"](payload["video"], num_frames=49, scale_factor=0.3)
    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames):
        path = output / f"{index:03d}.png"
        Image.fromarray(frame).save(path)
        paths.append(str(path))
    return paths


def score_physics(session, videos: dict[str, str]) -> float:
    ordered = sorted(videos.items())
    result = session.invoke({
        "videos": [Path(video) for video, _ in ordered],
        "captions": [caption for _, caption in ordered],
    })
    values = result.outputs["probabilities"].data
    if (not isinstance(values, list) or not values or len(values) != len(ordered)
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in values)):
        raise RuntimeError("VideoCon-Physics did not score every video")
    return 100 * (sum(values) / len(values))


def evaluate(benchmark, context, official, staged):
    judge = benchmark.judges["judge"]
    instruction_scores, physics_scores = {}, {}
    for split, videos in sorted(staged.items()):
        for kind, scores in (("instruction", instruction_scores), ("physics", physics_scores)):
            # Each released CLI starts a seeded stream for one split/metric.
            # Include its state in requests so cached answers resume that stream.
            state, rows = {}, []
            for index, video in enumerate(sorted(videos)):
                instruction = Path(video).stem.split("_", 1)[1].replace("_", " ")
                text = prompt(benchmark._repo(), kind, instruction, benchmark.option("zeroshot"))
                if kind == "instruction":
                    frames = context.call(prepare_frames, {
                        "repo": str(benchmark._repo()), "video": video,
                        "output": str(official / "frames" / split / str(index)),
                    }, runtime=benchmark.runtime_id, name=f"dreamgen-{split}-{index}-frames")
                    inputs = {
                        "content": [{"type": "text", "text": text}] + [
                            {"type": "image", "index": i} for i in range(len(frames))],
                        "images": [Path(path) for path in frames],
                    }
                else:
                    inputs = {
                        "content": [{"type": "video", "index": 0}, {"type": "text", "text": text}],
                        "videos": [Path(video)],
                    }
                answer = judge.invoke({**inputs, "sampling_state": state},
                                      parameters={"max_tokens": 4, "seed": benchmark.option("judge_seed")})
                state = answer.outputs["sampling_state"].data
                raw = answer.outputs["text"].data
                # Both released scripts count only a leading '1' as success.
                value = int(raw.strip().startswith("1"))
                rows.append({"video": video, "reply": raw, "prediction": value})
            scores[split] = 100 * sum(row["prediction"] for row in rows) / len(rows)
            write_json(official / split / f"{kind}.json", rows)
    return instruction_scores, physics_scores
