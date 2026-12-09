"""RBench's VLM score tables: which tables may stand for a run, and what they add up to.

A table is adopted only from a source whose judge evidence matches this run: the same judge
revision and settings, the same upstream scripts, the same official prompts and, video by video,
the same files. One check serves a judging run resumed group by group, a complete earlier
evaluation imported whole, and shards judged apart and merged. Sources use the official
layout with a ``judge_evidence.json``.
"""
import json
from pathlib import Path
import re
import shutil

from .official import (
    GROUP_COUNTS, REVISION, TASKS, category, expected_names, metrics_of, normalized_task_mean,
    prompts, prompts_sha256, script, sha256, table, validate_scores,
)

# The judge settings a source must share with this run.
SETTINGS = ("judge_revision", "upstream_commit", "max_new_tokens", "seed")


def identity(data, repo, group, videos, judge):
    """What a group's tables depend on: the judge settings, the upstream scripts, the official
    prompts and each video's content (``videos``: name -> sha256)."""
    return {**judge, "upstream_commit": REVISION, "group": group, "prompts_sha256": prompts_sha256(data, group),
            "scripts": {metric: sha256(script(repo, group, metric)) for metric in metrics_of(group)},
            "videos": {row["name"]: videos[row["name"]] for row in prompts(data, group)}}


def evidence(identity, extra=()):
    """``identity`` as a source's ``judge_evidence.json`` records it."""
    group = identity["group"]
    return {**{key: identity[key] for key in SETTINGS}, **dict(extra), "groups": [group],
            "input_prompts_sha256": {group: identity["prompts_sha256"]},
            "scripts": {f"eval/{category(group)}/{metric}.py": digest for metric, digest in identity["scripts"].items()},
            "input_videos_sha256": identity["videos"]}


def merged(identities, extra=()):
    """The ``judge_evidence.json`` of a source holding several groups' tables."""
    records = [evidence(item, extra) for item in identities]
    record = {**records[0], "groups": [item["group"] for item in identities]}
    for key in ("input_prompts_sha256", "scripts", "input_videos_sha256"):
        record[key] = {name: value for each in records for name, value in each[key].items()}
    return record


def recorded_videos(source, record):
    """The video hashes a source's tables were judged on: recorded with the judge evidence, or
    (historical sources) in the inventory the judging job was prepared from."""
    if record.get("input_videos_sha256"):
        return record["input_videos_sha256"]
    inventory = Path(source).parent / "input_manifest.json"
    if inventory.is_file():
        rows = json.loads(inventory.read_text())
        hashes = {row["name"]: row["sha256"] for row in rows}
        if len(hashes) != len(rows):
            raise ValueError("duplicate entries in the judged video inventory")
        return hashes
    # Historical framework exports name each video by its content address.
    manifest = Path(source) / "manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text())
        hashes = {row["case_id"]: Path(row["video"]).stem for row in rows}
        if len(hashes) == len(rows) and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values()):
            return hashes
    raise ValueError(f"{source}: no record of the videos its tables were judged on")


def adopt(source, expected, work, *, export, source_export=None):
    """Copy the tables of ``expected["group"]`` from ``source`` into ``work`` (official layout under
    ``export``) after checking they were judged as this run would judge them; returns a record
    of each table. Raises when any table is missing, differs or was judged otherwise."""
    source, group = Path(source), expected["group"]
    record = json.loads((source / "judge_evidence.json").read_text())
    for key in SETTINGS:
        if record.get(key) != expected[key]:
            raise ValueError(f"{source}: judged with {key}={record.get(key)!r}, this run uses {expected[key]!r}")
    if record.get("input_prompts_sha256", {}).get(group) != expected["prompts_sha256"]:
        raise ValueError(f"{source}: judged on other official prompts for {group}")
    judged = recorded_videos(source, record)
    changed = [name for name, digest in expected["videos"].items() if judged.get(name) != digest]
    if changed:
        raise ValueError(f"{source}: {len(changed)} {group} videos differ from the judged ones, e.g. {changed[0]}")
    tables = []
    for metric, digest in expected["scripts"].items():
        suffix = f"eval/{category(group)}/{metric}.py"
        if [d for path, d in record.get("scripts", {}).items() if path.endswith(suffix)] != [digest]:
            raise ValueError(f"{source}: {group} was judged with another {suffix}")
        origin = table(source, source_export or export, group, metric)
        if not origin.is_file():
            raise FileNotFoundError(origin)
        validate_scores(origin, expected_names(metric, list(expected["videos"])), metric=metric)
        target = table(work, export, group, metric)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != origin.read_bytes():
            raise ValueError(f"{target} already holds different scores")
        shutil.copyfile(origin, target)
        tables.append({"group": group, "metric": metric, "rows": len(expected["videos"]),
                       "source": str(origin.resolve()), "sha256": sha256(origin)})
    return tables


def summary(work, export, groups):
    """The VLM metrics of the adopted tables: each task's normalized mean and their mean, and each
    embodiment metric's raw mean."""
    import csv

    metrics, task_rows = {}, []
    for group in groups:
        for metric in metrics_of(group):
            with table(work, export, group, metric).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if group in TASKS:
                metrics[f"{group}_qwen_score"] = normalized_task_mean(rows)
                task_rows.extend(rows)
            else:
                metrics[f"{group}_{metric}_raw_mean"] = sum(float(row["score"]) for row in rows) / len(rows)
    if task_rows:
        key = "all_tasks_qwen_score" if set(TASKS) <= set(groups) else "selected_tasks_qwen_score"
        metrics[key] = normalized_task_mean(task_rows)
    metrics["judged_videos"] = sum(GROUP_COUNTS[group] for group in groups)
    metrics["vlm_score_rows"] = sum(GROUP_COUNTS[group] * len(metrics_of(group)) for group in groups)
    return metrics
