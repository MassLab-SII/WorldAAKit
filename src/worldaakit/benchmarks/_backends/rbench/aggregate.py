"""RBench's official embodiment aggregation (eval/4_embodiments/8_summarize_robot_results.py),
in the judge's environment, over this run's adopted VLM tables and validated motion results.

The motion results come from an earlier motion run (its ``motion_evidence.json``); they are used
only for the same upstream scripts, prompts and videos. Upstream joins the VLM tables and the
motion table by numeric video name, so the tables are staged with their prompt-order aliases.
"""
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from .motion import validate_motion
from .official import (
    EMBODIMENT_METRICS, EMBODIMENTS, MOTION_SCRIPTS, REVISION, STABILITY, expected_names, motion_table, prompts,
    prompts_sha256, sha256, table, validate_scores, video,
)

COLUMNS = ("PSS", "TAC", "RSS", "MS", "MA", "Task_Completion", "Visual_Quality")


def motion_source(source, group, *, work, export, data, repo):
    """The motion table of ``group`` in ``source``, checked against this run's inputs."""
    source = Path(source)
    record = json.loads((source / "motion_evidence.json").read_text())
    if record.get("upstream_commit") != REVISION:
        raise ValueError(f"{source}: motion scored with another upstream revision")
    if record.get("input_prompts_sha256", {}).get(group) != prompts_sha256(data, group):
        raise ValueError(f"{source}: motion scored on other {group} prompts")
    names = [row["name"] for row in prompts(data, group)]
    entries = record.get("groups", {}).get(group, [])
    if [entry["name"] for entry in entries] != names:
        raise ValueError(f"{source}: motion coverage of {group} differs")
    for entry in entries:
        if sha256(video(work, export, group, entry["name"])) != entry["sha256"]:
            raise ValueError(f"{source}: motion was scored on another {entry['name']}")
    for name in MOTION_SCRIPTS:
        if record.get("scripts", {}).get(name) != sha256(Path(repo) / "eval/4_embodiments" / name):
            raise ValueError(f"{source}: motion scored with another {name}")
    path = motion_table(source, export, group)
    validate_motion(path, len(names))
    if record.get("motion_results_sha256", {}).get(group) != sha256(path):
        raise ValueError(f"{source}: the {group} motion table changed after scoring")
    return path


def stage_vlm(source, target, names, metric):
    """A VLM table with each video named by its prompt-order alias."""
    rows = validate_scores(source, expected_names(metric, names), metric=metric)
    if metric == STABILITY and any(not str(row.get("option", "")).strip() for row in rows):
        raise ValueError(f"{source}: stability options are missing; the official penalties need them")
    aliases = {name: f"{index:04d}" for index, name in enumerate(names, 1)}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "name": Path(row["name"]).stem if metric == STABILITY else aliases[row["name"]]})


def aggregate(payload):
    """Each embodiment's official score (the mean of its penalized Task_Completion and
    Visual_Quality) from the tables in ``payload["work"]`` and the motion sources."""
    work, data, repo, export = Path(payload["work"]), Path(payload["data"]), Path(payload["repo"]), payload["export"]
    output = work / "aggregation"
    evidence, scores = {"motion_sources": {}, "script": sha256(repo / "eval/4_embodiments/8_summarize_robot_results.py")}, {}
    for group in EMBODIMENTS:
        names = [row["name"] for row in prompts(data, group)]
        motion = motion_source(payload["motion"][group], group, work=work, export=export, data=data, repo=repo)
        staged = motion_table(output, export, group)
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(motion, staged)
        for metric in EMBODIMENT_METRICS:
            stage_vlm(table(work, export, group, metric), table(output, export, group, metric), names, metric)
        subprocess.run([sys.executable, str(repo / "eval/4_embodiments/8_summarize_robot_results.py"),
                        "--i2v_model_name", export, "--robot_type", group, "--qwen_eval_name", "qwen_local"],
                       cwd=output, check=True)
        result = output / "results/4_embodiments" / export / group / "score_summary_penalized_qwen.csv"
        with result.open() as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != len(names) + 1 or rows[-1]["name"] != "MEAN"
                or {row["name"] for row in rows[:-1]} != {f"{i:04d}" for i in range(1, len(names) + 1)}):
            raise ValueError(f"the official aggregation dropped or duplicated {group} videos")
        if not all(math.isfinite(float(row[key])) for row in rows for key in COLUMNS):
            raise ValueError(f"the official aggregation of {group} is not finite")
        scores[group] = (float(rows[-1]["Task_Completion"]) + float(rows[-1]["Visual_Quality"])) / 2
        evidence["motion_sources"][group] = {"source": str(Path(payload["motion"][group]).resolve()), "sha256": sha256(motion)}
    (work / "aggregation_evidence.json").write_text(json.dumps(evidence, indent=2))
    return {"embodiment_scores": scores}
