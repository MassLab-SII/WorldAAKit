"""Official StEvo prompts and voting using an injected judge role."""

from hashlib import sha256
from pathlib import Path
import re

from ..._shared.chat_judges import OpenAIChat
from .protocol import VOTE_MODES, parse_label, vote
from .qwen_judge import QwenNativeVideo


SCORERS = {
    "judge": (
        (OpenAIChat, "default", ('text',)),
        (QwenNativeVideo, "default", ('text',)),
    ),
}


class Query:
    """Allocate a deterministic sequence of judge requests for a single task."""

    def __init__(self, judge, case_id):
        self.judge = judge
        self.counter = int.from_bytes(sha256(case_id.encode()).digest()[:4], "big") << 8

    def __call__(self, prompt, media, kind):
        return self.many([(prompt, media, kind)])[0]

    def many(self, jobs):
        batch, params = [], []
        for prompt, media, kind in jobs:
            inputs = {"video": Path(media)} if kind == "video" else {"images": [Path(media)]}
            batch.append({"prompt": prompt, **inputs})
            params.append({"seed": self.counter})
            self.counter += 1
        return [r.outputs["text"].data for r in self.judge.invoke_many(batch, parameters=params)]


def score_one(row, funcs, query, *, ensemble_size=3, camera_controlled=False):
    if type(ensemble_size) is not int or ensemble_size < 1:
        raise ValueError("ensemble_size must be positive")
    task = row["task"]
    prompts = task["prompts"]
    trigger, occlusion = funcs["_compute_requested_fields"](
        prompts["video_WM"],
        prompts.get("camera_WM", ""),
        (task.get("camera_control") or {}).get("lingbot", ""),
        camera_controlled=camera_controlled,
    )
    edit = task["evaluation"]["init2final_edit_prompt"]
    specifications = {
        "occlusion_done": funcs["build_occlusion_judge_prompt"](occlusion),
        "trigger_applied": funcs["build_trigger_judge_prompt"](trigger),
        "artifact": funcs["build_artifact_judge_prompt"](occlusion, edit),
        "coherence": funcs["build_coherence_judge_prompt"](occlusion),
    }
    calls, votes = [], {}

    def ask(prompt, media, kind, metric):
        raw = query(prompt, media, kind)
        calls.append(
            {
                "metric": metric,
                "prompt": prompt,
                "media": media,
                "media_type": kind,
                "raw": raw,
            }
        )
        return raw

    result = {
        "task_id": row["task_id"],
        "task_level": task["level"],
        "vote_modes": VOTE_MODES,
        "calls": calls,
        "votes": votes,
    }

    def ask_many(jobs):
        batch_query = getattr(query, "many", None)
        if batch_query is None:
            return [
                ask(prompt, media, kind, metric) for prompt, media, kind, metric in jobs
            ]
        raws = batch_query([(prompt, media, kind) for prompt, media, kind, _ in jobs])
        if len(raws) != len(jobs):
            raise ValueError("batch judge returned wrong response count")
        checked = []
        for (prompt, media, kind, metric), raw in zip(jobs, raws, strict=True):
            for attempt in range(3):
                try:
                    parse_label(raw, metric)
                    break
                except ValueError:
                    if attempt == 2:
                        raise
                    print(f"STEVO invalid {metric} response; retrying identical request "
                          f"({attempt + 2}/3)", flush=True)
                    retry = batch_query([(prompt, media, kind)])
                    if len(retry) != 1:
                        raise ValueError("retry judge returned wrong response count")
                    raw = retry[0]
            checked.append(raw)
            calls.append(
                {
                    "metric": metric,
                    "prompt": prompt,
                    "media": media,
                    "media_type": kind,
                    "raw": raw,
                }
            )
        return checked

    jobs = [
        (prompt, row["video"], "video", key)
        for key, prompt in specifications.items()
        for _ in range(ensemble_size)
    ]
    raws = ask_many(jobs)
    for (prompt, media, kind, key), raw in zip(jobs, raws, strict=True):
        votes.setdefault(key, []).append(parse_label(raw, key))
    for key in specifications:
        result[key] = vote(votes[key], VOTE_MODES[key])
    predict = funcs["build_se_predict_prompt"](
        prompts.get("camera_WM", "").strip() or None
    )
    raw = ask(predict, row["image"], "image", "expected_process")
    from .server import final_response

    prediction = final_response(raw)
    lines = re.findall(
        r"^\s*Process:\s*(.+)$", prediction, re.IGNORECASE | re.MULTILINE
    )
    if not lines:
        raise ValueError("state prediction requires a nonempty Process: line")
    process = funcs["_parse_process_line"](prediction)
    prompt = funcs["build_se_verify_prompt"](
        process, camera_controlled=camera_controlled
    )
    raws = ask_many([(prompt, row["video"], "video", "state_evol")] * ensemble_size)
    votes["state_evol"] = [parse_label(raw, "state_evol") for raw in raws]
    result["state_evol"] = vote(votes["state_evol"], VOTE_MODES["state_evol"])
    result["expected_process"] = process
    return result
