"""Lightweight input/label validation and transparent STEVO aggregation."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import yaml

LABELS = ("occlusion_done", "trigger_applied", "artifact", "coherence", "state_evol")
VOTE_MODES = dict.fromkeys(LABELS, "majority") | {"coherence": "unanimous_true"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def discover_tasks(root):
    root = Path(root).resolve()
    rows, seen = [], set()
    for path in sorted(root.rglob("*.yaml")):
        if path.stem != path.parent.name:
            continue
        task = yaml.safe_load(path.read_text())
        task_id = task.get("id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
            raise ValueError(f"invalid task id: {path}")
        if task_id in seen:
            raise ValueError(f"duplicate STEVO task id: {task_id}")
        seen.add(task_id)
        if task_id != path.stem:
            raise ValueError(f"task id must match directory: {path}")
        images = [
            path.with_name(task_id + "_init_frame" + ext)
            for ext in (".png", ".jpeg", ".jpg")
        ]
        images = [p for p in images if p.is_file()]
        if len(images) != 1:
            raise ValueError(f"expected one initial image: {task_id}")
        prompt = task.get("prompts", {}).get("video_WM")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"missing video_WM: {task_id}")
        rows.append(
            {
                "task_id": task_id,
                "task": task,
                "yaml": str(path),
                "image": str(images[0]),
                "prompt": prompt.strip(),
                "yaml_sha256": digest(path),
                "image_sha256": digest(images[0]),
            }
        )
    if not rows:
        raise ValueError(f"no STEVO task YAMLs in {root}")
    return rows


def parse_label(raw, key):
    from .server import final_response

    raw = final_response(raw)
    if key == "state_evol":
        matches = re.findall(
            r"^\s*VERDICT:\s*(Yes|No)\s*$", raw, re.IGNORECASE | re.MULTILINE
        )
        if len(matches) != 1:
            raise ValueError("expected exactly one VERDICT: Yes/No")
        return matches[0].lower() == "yes"
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value)
    try:
        record = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid judge JSON for {key}") from exc
    if not isinstance(record, dict) or type(record.get(key)) is not bool:
        raise ValueError(f"judge must return a JSON boolean for {key}")
    return record[key]


def vote(values, mode):
    if not values or any(type(v) is not bool for v in values):
        raise ValueError("vote requires nonempty boolean labels")
    if mode == "unanimous_true":
        return any(values)
    if mode == "unanimous":
        return all(values)
    if mode != "majority":
        raise ValueError("unknown vote mode")
    return sum(values) * 2 > len(values)


def aggregate(rows, *, available):
    ids = [r["task_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids) or len(ids) > available:
        raise ValueError("invalid STEVO score coverage")
    for row in rows:
        if any(type(row.get(k)) is not bool for k in LABELS):
            raise ValueError("all five STEVO labels must be present and boolean")
    controlled = [r for r in rows if r["occlusion_done"] and r["trigger_applied"]]
    metrics = {
        "scored_samples": len(rows),
        "available_samples": available,
        "dataset_coverage": len(rows) / available,
        "paper_coverage": len(rows) / 225,
        "controlled_samples": len(controlled),
    }
    names = {
        "occlusion_done": "observation_control",
        "trigger_applied": "action_control",
        "artifact": "artifact",
        "coherence": "coherence",
        "state_evol": "state_progress",
    }
    for group, suffix in [(rows, "all"), (controlled, "controlled")]:
        if not group:
            continue
        for key, name in names.items():
            metrics[f"{name}_{suffix}_pct"] = (
                100 * sum(r[key] for r in group) / len(group)
            )
        metrics[f"physical_plausibility_{suffix}_pct"] = (
            100 * sum(not r["artifact"] for r in group) / len(group)
        )
        metrics[f"evolution_success_{suffix}_pct"] = (
            100
            * sum(
                r["state_evol"] and not r["artifact"] and r["coherence"] for r in group
            )
            / len(group)
        )
    metrics["control_success_all_pct"] = 100 * len(controlled) / len(rows)
    # Official summarize_results defines task success independently of control.
    # Retain the stricter control-gated conjunction under an explicit name.
    metrics["task_success_all_pct"] = metrics["evolution_success_all_pct"]
    metrics["joint_control_and_task_success_all_pct"] = (
        100
        * sum(
            r["state_evol"] and not r["artifact"] and r["coherence"] for r in controlled
        )
        / len(rows)
    )
    result = {
        "metrics": metrics,
        "rows": rows,
        "protocol_complete": False,
        "leaderboard_comparable": False,
        "undefined_controlled_metrics": not controlled,
    }
    if all("votes" in row for row in rows):
        paper = aggregate_paper(rows, available=available)
        result.update(primary_profile=paper["profile"],
                      primary_metrics=paper["metrics"], paper=paper,
                      legacy_metrics_profile="public-code-defaults")
    return result


PAPER_VOTE_MODES = dict.fromkeys(LABELS, "majority") | {"state_evol": "unanimous"}


def aggregate_paper(rows, *, available):
    """Recompute paper section 3.2 voting/filtering from immutable raw votes.

    Conditional rates use the control-passing subset, as described in the text.
    Also expose joint/all-scored rates without assuming Table 2's denominator.
    This cannot reproduce Gemini or its media preprocessing with a Qwen judge.
    """
    relabeled = []
    for row in rows:
        labels = {}
        for key in LABELS:
            values = row.get("votes", {}).get(key)
            if (not isinstance(values, list) or len(values) != 3
                    or any(type(v) is not bool for v in values)):
                raise ValueError(f"paper profile requires three boolean votes: {key}")
            labels[key] = vote(values, PAPER_VOTE_MODES[key])
        relabeled.append({"task_id": row["task_id"], **labels})
    result = aggregate(relabeled, available=available)
    metrics = result["metrics"]
    success_count = sum(r["occlusion_done"] and r["trigger_applied"]
                        and r["state_evol"] and r["coherence"] and not r["artifact"]
                        for r in relabeled)
    metrics["success_count"] = success_count
    metrics["task_success_controlled_pct"] = (
        100 * success_count / metrics["controlled_samples"]
        if metrics["controlled_samples"] else None
    )
    # No ambiguous generic Task Success from the public-code aggregation.
    metrics.pop("task_success_all_pct")
    result.update(profile="paper-section-3.2-qwen-v1",
                  vote_modes=PAPER_VOTE_MODES,
                  primary_metric="task_success_controlled_pct",
                  limitations=["Qwen judge, not Gemini 3.1 Pro",
                               "video preprocessing depends on judge transport configuration",
                               "Table 2 historical denominator not independently verified"],
                  rows=relabeled)
    return result


def upstream_functions(
    repo, filenames=("control_judge.py", "quality_judge.py", "se_judge.py")
):
    """Load unchanged upstream functions without importing its missing legacy runners.

    The published revision references benchmark.runners, absent from that checkout.
    Only function definitions are compiled; their bodies and prompts stay unchanged.
    No VLM SDK, evaluator entry point, or import-time execution is invoked.
    """
    import __future__

    import typing
    from collections import defaultdict

    namespace = dict(
        vars(typing), json=json, re=re, yaml=yaml, Path=Path, defaultdict=defaultdict
    )
    for filename in filenames:
        path = Path(repo) / "eval" / filename
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        namespace[target.id] = value
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        module = ast.Module(body=functions, type_ignores=[])
        exec(  # noqa: S102 — trusted pinned upstream function definitions only
            compile(
                module, str(path), "exec", flags=__future__.annotations.compiler_flag
            ),
            namespace,
        )
    return namespace


def merge_results(groups, expected_ids):
    rows = [row for group in groups for row in group]
    ids = [row["task_id"] for row in rows]
    if len(ids) != len(expected_ids) or set(ids) != set(expected_ids):
        raise ValueError("combined STEVO task coverage is incomplete or duplicated")
    return aggregate(rows, available=len(expected_ids))


def upstream_statistics(rows, repo):
    functions = upstream_functions(repo, ("summarize_results.py",))
    tasks = [dict(row) for row in rows]
    for row in tasks:
        functions["_annotate_task"](row)
    by_level, overall = functions["compute_level_stats"](tasks)
    return {"by_level": by_level, "overall": overall, "tasks": tasks}
