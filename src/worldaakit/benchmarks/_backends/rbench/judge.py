"""RBench's official Qwen3-VL scoring, in the judge's environment.

Each upstream script (eval/5_tasks/<task>.py, eval/4_embodiments/{1,2,3}_*.py) keeps its prompts,
frame grids, generation and parsing; only its model loader returns the judge loaded once here,
so one process scores every table. Upstream indexes grids by four-digit names in prompt order,
so each group's videos are aliased 0001.mp4, ... in that order. A table is written into its
group's directory with the group's judge evidence; a directory that already holds a complete
table for a metric is not judged again.
"""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .official import (
    GROUP_COUNTS, TASKS, expected_names, metrics_of, prompts, script, table, validate_grids, validate_scores, video,
)
from .scores import evidence

SEED = 42  # the global torch seed set once before judging, as the reference run did
STATE_EXPORT = "videos"  # the export label of a group's own state directory
# What a group's tables must share when it is judged in several processes.
RUNTIME = ("torch", "transformers", "generation_config")


def load(path):
    spec = importlib.util.spec_from_file_location("rbench_official_" + Path(path).stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aliases(root, export, group, names, scratch):
    """``group``'s videos as 0001.mp4, ... in official prompt order."""
    directory = Path(scratch) / "numeric" / group / "videos"
    directory.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names, 1):
        source, alias = video(root, export, group, name).resolve(), directory / f"{index:04d}.mp4"
        if not alias.exists():
            alias.symlink_to(source)
        elif alias.resolve() != source:
            raise ValueError(f"{alias} already names another video")
    return directory


def pending(job):
    """The metrics of a job's group still lacking a complete table in its directory."""
    names = [row["name"] for row in prompts(job["data"], job["identity"]["group"])]
    left = []
    for metric in metrics_of(job["identity"]["group"]):
        path = table(job["out"], STATE_EXPORT, job["identity"]["group"], metric)
        try:
            validate_scores(path, expected_names(metric, names), metric=metric)
        except (OSError, ValueError, KeyError):
            left.append(metric)
    return left


def judge(payload):
    """Score every pending table of ``payload["jobs"]`` (one per group: its ``identity`` and
    ``out`` directory) on the videos exported below ``payload["videos"]``."""
    jobs = [{**job, "data": payload["data"]} for job in payload["jobs"]]
    work = [(job, pending(job)) for job in jobs]
    if not any(metrics for _, metrics in work):
        return {"judged": 0}
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.manual_seed(SEED)
    processor = AutoProcessor.from_pretrained(payload["judge_model"], local_files_only=True)
    memory = payload.get("max_memory_gib")
    model = AutoModelForImageTextToText.from_pretrained(
        payload["judge_model"], dtype="auto", device_map="auto", local_files_only=True,
        **({"max_memory": {**{i: f"{memory}GiB" for i in range(torch.cuda.device_count())}}} if memory else {}))
    model.eval()
    runtime = {"judge_model": str(payload["judge_model"]), "torch": torch.__version__,
               "transformers": transformers.__version__, "generation_config": model.generation_config.to_dict(),
               "device_map": {key: str(value) for key, value in getattr(model, "hf_device_map", {}).items()}}
    judged = 0
    for job, metrics in work:
        group, out = job["identity"]["group"], Path(job["out"])
        record = out / "judge_evidence.json"
        if record.is_file() and len(metrics) < len(metrics_of(group)):
            earlier = json.loads(record.read_text())
            if any(earlier.get(key) != runtime[key] for key in RUNTIME):
                raise ValueError(f"{group} was partly judged with another judge runtime; remove {out} to judge it anew")
        record.write_text(json.dumps(evidence(job["identity"], runtime), indent=2))
        names = [row["name"] for row in prompts(payload["data"], group)]
        numeric = aliases(payload["videos"], payload["export"], group, names, payload["scratch"])
        for metric in metrics:
            module = load(script(payload["repo"], group, metric))
            preprocess = module.Video_preprocess()
            grids = preprocess.convert_video_to_grid(str(numeric))  # each script's own grid layout
            validate_grids(grids, GROUP_COUNTS[group], metric)
            result = table(out, STATE_EXPORT, group, metric)
            module.args = SimpleNamespace(
                read_prompt_file=str(Path(payload["data"]) / "prompts" / f"{group}_prompts.json"),
                image_grid_path=grids, video_path=str(numeric), output_path=str(result.parent),
                model="qwen_local", qwen_model_path=str(payload["judge_model"]),
                max_new_tokens=payload["max_new_tokens"])
            module.AutoProcessor = SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor)
            module.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda *args, **kwargs: model)
            print(f"judging {group}/{metric}: {GROUP_COUNTS[group]} videos", flush=True)
            (module.run_qwen_local if group in TASKS else module.main)()
            validate_scores(result, expected_names(metric, names), metric=metric)
            judged += 1
    return {"judged": judged}
