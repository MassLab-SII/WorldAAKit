"""RBench's official layout (ReVidgen b03df27): its nine groups, where the upstream scripts read
videos and write score tables, and the checks every score table must pass. Standard library
only, so the judge, motion and aggregation environments all import it."""
import csv
import hashlib
import json
import math
from pathlib import Path

REVISION = "b03df27f0376faa148dcd8cd620a1989a32ca979"
SOURCE = {"id": "revidgen", "url": "https://github.com/DAGroup-PKU/ReVidgen.git", "revision": REVISION}
GROUP_COUNTS = {
    "common_manipulation": 50, "long-horizon_planning": 50, "multi-entity_collaboration": 50,
    "spatial_relationship": 50, "visual_reasoning": 50,
    "dual_arm": 100, "single_arm": 100, "quad": 100, "humanoid": 100,
}
TASKS = tuple(GROUP_COUNTS)[:5]
EMBODIMENTS = tuple(GROUP_COUNTS)[5:]
EMBODIMENT_METRICS = ("1_robot_subject_stability", "2_physical_plausibility", "3_task_adherence_consistency")
STABILITY = EMBODIMENT_METRICS[0]
MOTION_SCRIPTS = ("4_create_meta_info.py", "5_motion_amplitude.py", "6_motion_smoothness.py", "7_motion_total_score.py")
JUDGE = "qwen_local"  # upstream's name for the local Qwen3-VL judge
NAME = r"[A-Za-z0-9_-]+"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category(group):
    return "5_tasks" if group in TASKS else "4_embodiments"


def metrics_of(group):
    """The official VLM metrics a group is judged by: its task, or the three embodiment ones."""
    return (group,) if group in TASKS else EMBODIMENT_METRICS


def script(repo, group, metric):
    return Path(repo) / "eval" / category(group) / f"{metric}.py"


def video(root, export, group, name):
    return Path(root) / "data" / export / group / "videos" / f"{name}.mp4"


def table(root, export, group, metric):
    """Where the upstream script writes ``metric``'s score table for ``group``."""
    base = Path(root) / "results" / category(group) / export / group
    return base / JUDGE / "results.csv" if group in TASKS else base / "VQA" / JUDGE / metric / "results.csv"


def motion_table(root, export, group):
    return Path(root) / "results/4_embodiments" / export / group / "motion/results.json"


def prompts(data, group):
    """The official input rows of ``group``: their count and unique names are checked."""
    rows = json.loads((Path(data) / "prompts" / f"{group}_prompts.json").read_text())
    if not isinstance(rows, list) or len(rows) != GROUP_COUNTS[group] or len({r["name"] for r in rows}) != len(rows):
        raise ValueError(f"expected {GROUP_COUNTS[group]} uniquely named official inputs for {group}")
    return rows


def prompts_sha256(data, group):
    return sha256(Path(data) / "prompts" / f"{group}_prompts.json")


def grid_names(metric, count):
    """The grid files upstream writes for ``count`` numerically aliased videos."""
    suffix = "jpeg" if metric == STABILITY else "jpg"
    return [f"{i:04d}.{suffix}" for i in range(1, count + 1)]


def expected_names(metric, names):
    """The ``name`` column of a complete table: the stability script records grid files."""
    return grid_names(metric, len(names)) if metric == STABILITY else list(names)


def validate_scores(path, expected, *, metric):
    """The rows of a complete score table: exactly the expected names, each with a finite score in
    the metric's range (stability 1–15, others 1–5)."""
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["name"] for row in rows]
    if len(names) != len(expected) or set(names) != set(expected) or len(set(names)) != len(names):
        raise ValueError(f"RBench score coverage mismatch: {path}")
    maximum = 15 if metric == STABILITY else 5
    for row in rows:
        try:
            score = float(row["score"])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"invalid score in {path}: {row}") from error
        if not math.isfinite(score) or not 1 <= score <= maximum:
            raise ValueError(f"invalid score in {path}: {row}")
    return rows


def validate_grids(directory, count, metric):
    names = {p.name for p in Path(directory).iterdir() if p.is_file() and p.name[0].isdigit()}
    expected = set(grid_names(metric, count))
    if names != expected:
        raise ValueError(f"incomplete grids for {metric}: missing {sorted(expected - names)}, extra {sorted(names - expected)}")
    if any((Path(directory) / name).stat().st_size == 0 for name in names):
        raise ValueError(f"incomplete grids for {metric}: empty image")


def normalized_task_mean(rows):
    """Official eval/5_tasks/summary_scores.py: each score as (score - 1) / 4, averaged."""
    return sum((float(row["score"]) - 1) / 4 for row in rows) / len(rows)
