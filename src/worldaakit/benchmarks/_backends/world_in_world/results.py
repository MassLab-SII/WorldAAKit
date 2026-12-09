"""Readers for the pinned solvers' outputs: official summaries and per-episode evidence.

Nothing here computes a score. The navigation tasks are scored by
``downstream/evaluator.py``; Manipulation by the per-task ``summary.json`` that
``wiw_manip`` writes. This module checks that a summary covers exactly the episodes the
solver left evidence for, and extracts metrics and per-episode rows from it.
"""

from __future__ import annotations

import json
from pathlib import Path

from worldaakit.io import write_json


def read_summary(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("summary"), dict):
        raise ValueError(f"World-in-World summary lacks a summary object: {path}")
    return record


def episode_manifest(state_dir):
    """Per-episode evidence of a navigation run: ``<scene>/<episode>/metrics.jsonl`` and
    the ``A###`` step directories around it."""
    rows = []
    for episode in sorted(path for path in Path(state_dir).glob("*/*") if path.is_dir()):
        metrics = episode / "metrics.jsonl"
        if not metrics.is_file():
            continue
        steps = sorted(path for path in episode.glob("A[0-9]*") if path.is_dir())
        rows.append({"episode": str(episode), "metrics": str(metrics),
                     "steps": [{"path": str(step),
                                "files": [str(item) for item in sorted(step.iterdir()) if item.is_file()]}
                               for step in steps]})
    if not rows:
        raise RuntimeError(f"the solver left no per-episode evidence under {state_dir}")
    return rows


def check_navigation_summary(record, manifest, task):
    total = record["summary"].get("total_size")
    if type(total) is not int or total < 1 or total != len(manifest):
        raise ValueError(f"{task}: the summary covers {total!r} episodes but {len(manifest)} left metrics")
    details = record.get("details")
    if not isinstance(details, dict) or len(details) != total:
        raise ValueError(f"{task}: evaluator details cover {len(details) if isinstance(details, dict) else 0} "
                         f"of {total} episodes")


def manipulation_manifest(state_dir, eval_sets):
    rows = []
    for task in eval_sets:
        for path in sorted((Path(state_dir) / str(task) / "results").glob("episode_*.json")):
            rows.append({"task": str(task), "episode": str(path)})
    if not rows:
        raise RuntimeError(f"the Manipulation solver left no episode evidence under {state_dir}")
    return rows


def collect_manipulation_summary(state_dir, eval_sets, destination):
    """Aggregate the native per-task ``summary.json`` files over the requested tasks."""
    details, total, successes, steps = {}, 0, 0, 0.0
    for task in eval_sets:
        path = Path(state_dir) / str(task) / "summary.json"
        if not path.is_file():
            raise RuntimeError(f"native Manipulation summary missing for {task}: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        count, success, rows = record.get("total_num_tasks"), record.get("num_success"), record.get("details")
        if (type(count) is not int or count < 1 or type(success) is not int or not 0 <= success <= count
                or not isinstance(rows, dict) or len(rows) != count
                or sum(value.get("task_success") == 1 for value in rows.values()) != success
                or record.get("missing_ep_paths")):
            raise ValueError(f"incomplete or inconsistent native Manipulation result: {path}")
        total += count
        successes += success
        steps += float(record["avg_planner_steps"]) * count
        details[str(task)] = {"source": str(path), "episodes": rows}
    result = {"summary": {"total_num_tasks": total, "num_success": successes,
                          "success_rate": successes / total, "avg_planner_steps": steps / total},
              "details": details}
    write_json(destination, result)
    return result


def metrics(record, keys, task):
    summary = record["summary"]
    missing = [key for key in keys if key not in summary]
    if missing:
        raise ValueError(f"{task}: incomplete native summary, missing {missing}")
    values = {}
    for key in keys:
        value = summary[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{task}: summary field {key!r} is not numeric")
        values[key] = value
    return values


def samples(record, task):
    """Per-episode rows in the evaluator's own fields."""
    rows = []
    details = record.get("details") or {}
    if task == "Manipulation":
        for name, item in details.items():
            for episode, value in (item.get("episodes") or {}).items():
                rows.append({"task": name, "episode": episode, **value})
        return rows
    for key, info in details.items():
        row = {"episode": key}
        for field in ("score", "sr", "traj_len", "traj_dist", "demo_dist", "demo_len"):
            if field in info:
                row[field] = info[field]
        if isinstance(info.get("QA"), dict):
            row.update(pred=info["QA"].get("pred"), gt=info["QA"].get("gt"))
        rows.append(row)
    return rows


__all__ = ["check_navigation_summary", "collect_manipulation_summary", "episode_manifest",
           "manipulation_manifest", "metrics", "read_summary", "samples"]
