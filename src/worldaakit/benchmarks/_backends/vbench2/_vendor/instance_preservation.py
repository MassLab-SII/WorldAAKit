# Adapted from VBench2 fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490, Instance_detector/test.py and split.py.
# Changes: explicit local model, per-video scratch directories, fail on decode/inference errors.
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2

from ._models import (
    INSTANCE_MODEL_TYPE,
    INSTANCE_SYSTEM,
    INSTANCE_TEMPLATE,
    instance_assets,
)
from .utils import load_dimension_info


def split_video(video_path, folder):
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if fps <= 0 or frames / fps < 2:
        raise ValueError(
            f"Instance Preservation requires a readable video of at least 2 seconds: {video_path}"
        )
    os.environ["FPS"] = str(fps)
    # Official protocol: overlapping 2-second clips, starting at each whole second.
    for index in range(int(frames // fps) - 1):
        clip = Path(folder) / f"clip_{index:04d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-ss",
                str(index),
                "-t",
                "2",
                "-r",
                str(fps),
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-strict",
                "experimental",
                str(clip),
            ],
            check=True,
        )
        if not clip.is_file() or not clip.stat().st_size:
            raise RuntimeError(f"VBench2 clip extraction failed: {clip}")
        yield clip


def compute_instance_preservation(json_dir, device, submodules_dict, **kwargs):
    from swift.llm import (
        InferRequest,
        PtEngine,
        RequestConfig,
        get_model_tokenizer,
        get_template,
    )
    from swift.tuners import Swift

    os.environ.update(
        MAX_PIXELS="1003520",
        VIDEO_MAX_PIXELS="602112",
        VIDEO_MIN_PIXELS="100352",
        FPS_MAX_FRAMES="50",
        FPS_MIN_FRAMES="32",
    )
    adapter, base = instance_assets(submodules_dict)
    model, tokenizer = get_model_tokenizer(str(base), model_type=INSTANCE_MODEL_TYPE)
    model = Swift.from_pretrained(model, str(adapter))
    template = get_template(INSTANCE_TEMPLATE, tokenizer, INSTANCE_SYSTEM)
    engine = PtEngine.from_model_template(model, template)
    request_config = RequestConfig(max_tokens=512, temperature=0)
    videos, _ = load_dimension_info(json_dir, "instance_preservation", "en")
    results = []
    for video in videos:
        valid = True
        with TemporaryDirectory(prefix="vbench-instance-") as folder:
            for clip in split_video(video, folder):
                request = InferRequest(
                    messages=[
                        {
                            "role": "system",
                            "content": INSTANCE_SYSTEM,
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "video", "video": str(clip)},
                                {
                                    "type": "text",
                                    "text": "Does the video contain one or more of the following anomalies: sudden appearance, disappearance, fusion, fission?\nOptions:\nA. Yes\nB. No",
                                },
                            ],
                        },
                    ]
                )
                output = (
                    engine.infer([request], request_config)[0]
                    .choices[0]
                    .message.content
                )
                if not isinstance(output, str) or not output.strip():
                    raise RuntimeError(
                        f"VBench2 instance detector returned no answer: {video}"
                    )
                if "(A)" in output or "yes" in output.lower() or output == "A":
                    valid = False
                    break
        results.append({"video_path": video, "video_results": float(valid)})
    return sum(r["video_results"] for r in results) / len(results), results
