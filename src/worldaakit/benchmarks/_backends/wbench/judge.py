"""Reuse native WBench scoring functions; query the declared Role directly."""
from __future__ import annotations

import __future__
import ast
import base64
import json
import logging
import mimetypes
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from worldaakit.io import stable_hash, write_json

from ..._shared.chat_judges import OpenAIChat
from .qwen_judge import Qwen3VLNative
from .visual_judge import PAVRM

SCORERS = {
    "vlm_judge": (
        (OpenAIChat, "chat", ('message',)),
        (Qwen3VLNative, "default", ('message',)),
    ),
    "visual_judge": (
        (PAVRM, "default", ('scores',)),
    ),
}


def visual_plausibility(session, model_dir: Path) -> None:
    videos = sorted((model_dir / "videos").glob("case_*_combined.mp4"))
    answers = session.invoke_many([{"video": video} for video in videos])
    for video, answer in zip(videos, answers, strict=True):
        case_id = video.stem.removeprefix("case_").removesuffix("_combined")
        scores = answer.outputs["scores"].data
        write_json(model_dir / "evaluation" / "visual_plausibility" / f"case_{case_id}.json", {
            "case_id": case_id, "video_path": str(video), "score": scores["score"],
            "details": {"raw_score": scores["raw_score"]},
            "params": {"method": "pavrm_qwen3vl_a3b", "scale": "raw/5"},
            "error": None,
        })


def functions(path, *, names=None, namespace=None):
    """Load pinned functions/constants without importing GPU libraries or API clients."""
    scope = dict(namespace or {})
    scope.update(json=json, re=re, os=os, logger=logging.getLogger(__name__),
                 ThreadPoolExecutor=ThreadPoolExecutor, as_completed=as_completed)
    body = []
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    scope[target.id] = value
        if isinstance(node, ast.FunctionDef) and (names is None or node.name in names):
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    return scope


def prepare_media(payload):
    """Run only official clipping/sampling in the benchmark's isolated Runtime."""
    import cv2
    import numpy as np
    from PIL import Image

    repo = Path(payload["repo"])
    scope = {"cv2": cv2, "np": np, "Image": Image, "base64": base64, "tempfile": tempfile}
    scope = functions(repo / "src/metrics/vlm/vlm_evaluator.py",
                      names={"encode_video_to_b64url", "clip_video_to_b64url"}, namespace=scope)
    kind = payload["kind"]
    if kind in {"_sample_turn_frames", "_sample_early_late"}:
        scope = functions(repo / "src/metrics/interaction/vlm_interaction.py",
                          names={kind}, namespace=scope)
        result = scope[kind](*payload["args"], **payload["kwargs"])
    else:
        name = "_get_turn1_video_url" if kind == "turn1" else "evaluate_causal_fidelity"
        source = repo / "src/evaluate.py"
        node = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
        node.body = [statement for statement in node.body if not (
            isinstance(statement, ast.ImportFrom) and (statement.module or "").startswith("src."))]
        if kind == "causal":
            # The released function's prefix performs all frame sampling and
            # its too-few-frames check. Leave model invocation to the Role.
            stop = next(i for i, statement in enumerate(node.body)
                        if isinstance(statement, ast.Assign)
                        and isinstance(statement.targets[0], ast.Name)
                        and statement.targets[0].id == "client")
            node.body = node.body[:stop] + [ast.Return(value=ast.Name(id="frames", ctx=ast.Load()))]
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), scope)
        result = scope[name](*payload["args"], **payload["kwargs"])
    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=True)
    if kind == "turn1":
        path = output / "video.mp4"
        path.write_bytes(base64.b64decode(result.split(",", 1)[1], validate=True))
        return str(path)
    index = 0

    def files(value):
        nonlocal index
        if isinstance(value, Image.Image):
            path = output / f"{index:05d}.jpg"
            index += 1
            # Keep the released evaluator's image encoding before API transport.
            width, height = value.size
            if max(width, height) > 1024:
                scale = 1024 / max(width, height)
                value = value.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
            value.save(path, format="JPEG", quality=50)
            return str(path)
        if isinstance(value, dict):
            return {str(key): files(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [files(item) for item in value]
        return value

    return files(result)


class Judge:
    """The small native ask() interface, implemented with framework ports."""

    def __init__(self, role):
        self.role = role

    def ask(self, prompt, images=None, max_tokens=300,
            system_prompt=None, video_url=None):
        messages, content = [], []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if video_url:
            encoded = base64.b64encode(Path(video_url).read_bytes()).decode()
            content.append({"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}})
        elif images:
            for path in images:
                path = Path(path)
                mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
                encoded = base64.b64encode(path.read_bytes()).decode()
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        answer = self.role.invoke({"messages": messages},
                                  parameters={"max_tokens": max_tokens, "temperature": 0.1})
        text = answer.outputs["message"].data.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("WBench VLM judge must return textual message content")
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def score_case(benchmark, context, official, case, selected):
    repo = benchmark._repo()
    video = str(official / "work_dirs" / benchmark._model_name() / "videos" / f"case_{case.id}_combined.mp4")
    data = case.targets["annotations"].data
    client = Judge(benchmark.judges["vlm_judge"])

    def media(kind, *args, **kwargs):
        payload = {"repo": str(repo), "kind": kind, "args": args, "kwargs": kwargs}
        payload["output"] = str(official / "vlm-media" / case.id / stable_hash(payload)[:16])
        return context.call(prepare_media, payload, runtime=benchmark.runtime_id,
                            name=f"wbench-{case.id}-{kind}")

    def turn_frames(*args, **kwargs):
        return {int(key): value for key, value in media("_sample_turn_frames", *args, **kwargs).items()}

    def early_late(*args, **kwargs):
        return tuple({int(key): value for key, value in part.items()}
                     for part in media("_sample_early_late", *args, **kwargs))

    interaction = functions(repo / "src/metrics/interaction/vlm_interaction.py")
    interaction.update(_sample_turn_frames=turn_frames, _sample_early_late=early_late)
    types = {item.get("type") for item in data.get("interactions", ())}
    for metric in selected:
        if metric in {"scene_adherence", "subject_adherence", "causal_fidelity"} and metric not in data:
            continue
        if metric.endswith("_adherence") and metric.removesuffix("_adherence") in {
            "event_edit", "subject_action", "perspective_switch"
        } and metric.removesuffix("_adherence") not in types:
            continue
        try:
            if metric in {"scene_adherence", "subject_adherence"}:
                scope = functions(repo / f"src/metrics/setting_adherence/{metric}.py",
                                  namespace={"VLMClient": lambda **kwargs: client})
                source = repo / "src/evaluate.py"
                node = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                            if isinstance(node, ast.FunctionDef) and node.name == f"evaluate_{metric}")
                node.body = [statement for statement in node.body
                             if not isinstance(statement, ast.ImportFrom)]
                scope["_get_turn1_video_url"] = lambda *args, **kwargs: media("turn1", *args, **kwargs)
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec",
                             flags=__future__.annotations.compiler_flag), scope)
                result = scope[node.name](video, data, "cpu")
            elif metric == "causal_fidelity":
                frames = media("causal", video, data, "cpu")
                if isinstance(frames, dict):
                    result = frames  # Native missing-annotation/too-few-frames result.
                else:
                    scope = functions(repo / "src/metrics/physical/causal_fidelity.py")
                    result = scope["evaluate_case"](client, frames, data)
            else:
                result = interaction[f"evaluate_{metric.removesuffix('_adherence')}"](client, video, data)
        except Exception as error:
            # Same per-metric failure record as upstream _vlm_eval_case; the
            # official report retains its own missing-score denominator.
            result = {"score": None, "error": str(error)}
        write_json(official / "work_dirs" / benchmark._model_name()
                   / "evaluation" / metric / f"case_{case.id}.json",
                   {"case_id": case.id, "video_path": video, **result})


def evaluate(benchmark, context, official, cases):
    selected = benchmark._selected_metrics().intersection(benchmark.vlm_metrics)
    if not selected:
        return
    with ThreadPoolExecutor(max_workers=benchmark.option("vlm_workers")) as pool:
        futures = [pool.submit(score_case, benchmark, context, official, case, sorted(selected))
                   for case in cases]
        for future in futures:
            future.result()
