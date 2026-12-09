"""RBench's official motion metrics (eval/4_embodiments/4-7), in the motion environment.

The upstream scripts run unmodified with the command lines of scripts/rbench_eval_4embodiments.sh,
from a working directory that links the source's ``pkgs`` and the metric checkpoints where they
look for them. Videos are aliased 0001.mp4, ... in prompt order, as the VLM tables are, so the
official aggregation can join them.
"""
import json
import math
from pathlib import Path
import subprocess
import sys

from .official import MOTION_SCRIPTS, REVISION, motion_table, prompts, prompts_sha256, sha256, video

METRICS = ("perceptible_amplitude_robotic_manipulator", "motion_smoothness_score")


def validate_motion(path, count):
    """The rows of a complete motion table: every alias once, each metric finite and >= 0
    (smoothness <= 1)."""
    rows = json.loads(Path(path).read_text())
    if len(rows) != count or {str(row["index"]) for row in rows} != {f"{i:04d}" for i in range(1, count + 1)}:
        raise ValueError(f"motion coverage mismatch: {path}")
    for row in rows:
        for metric in METRICS:
            value = row.get(metric)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or value < 0 or (metric == "motion_smoothness_score" and value > 1)):
                raise ValueError(f"invalid {metric} in {path}")
    return rows


def link(target, source):
    target, source = Path(target), Path(source)
    if not target.exists():
        target.symlink_to(source, target_is_directory=True)
    elif target.resolve() != source.resolve():
        raise ValueError(f"{target} already links elsewhere")


def score(payload):
    """The motion tables of ``payload["groups"]``, written into ``payload["work"]`` (official layout
    under ``payload["export"]``) with their evidence and summary."""
    work, repo, data = Path(payload["work"]), Path(payload["repo"]), Path(payload["data"])
    link(work / "pkgs", repo / "pkgs")
    link(work / "checkpoints", payload["checkpoints"])
    evidence = {"upstream_commit": REVISION, "scripts": {}, "groups": {}, "input_prompts_sha256": {},
                "motion_results_sha256": {}}
    metrics = {}
    for group in payload["groups"]:
        rows = prompts(data, group)
        aliases = work / "motion_inputs" / group / "videos"
        aliases.mkdir(parents=True, exist_ok=True)
        entries = []
        for index, row in enumerate(rows, 1):
            source = video(payload["videos"], payload["export"], group, row["name"]).resolve()
            alias = aliases / f"{index:04d}.mp4"
            if not alias.exists():
                alias.symlink_to(source)
            elif alias.resolve() != source:
                raise ValueError(f"{alias} already names another video")
            entries.append({"name": row["name"], "alias": f"{index:04d}", "sha256": sha256(source)})
        numbered = aliases.parent / "prompts.json"
        numbered.write_text(json.dumps([{**row, "name": f"{i:04d}"} for i, row in enumerate(rows, 1)], indent=2))
        meta = motion_table(work, payload["export"], group)
        commands = {
            "4_create_meta_info.py": ["-v", str(aliases), "-i", str(numbered), "-o", str(meta)],
            "5_motion_amplitude.py": ["--meta_info_path", str(meta), "--target_type", "robotic_manipulator",
                                      "--box_threshold", "0.25", "--text_threshold", "0.20", "--grid_size", "30",
                                      "--device", "cuda"],
            "6_motion_smoothness.py": ["--meta_info_path", str(meta)],
            "7_motion_total_score.py": ["--meta_info_path", str(meta)],
        }
        for name in MOTION_SCRIPTS:
            path = repo / "eval/4_embodiments" / name
            evidence["scripts"][name] = sha256(path)
            subprocess.run([sys.executable, str(path), *commands[name]], cwd=work, check=True)
        values = validate_motion(meta, len(rows))
        metrics[f"{group}_motion_amplitude_mean"] = sum(r[METRICS[0]] for r in values) / len(values)
        metrics[f"{group}_motion_smoothness_mean"] = sum(r[METRICS[1]] for r in values) / len(values)
        evidence["groups"][group] = entries
        evidence["input_prompts_sha256"][group] = prompts_sha256(data, group)
        evidence["motion_results_sha256"][group] = sha256(meta)
        (work / "motion_evidence.json").write_text(json.dumps(evidence, indent=2))
    metrics["motion_videos"] = sum(len(entries) for entries in evidence["groups"].values())
    summary = {"metrics": metrics, "groups": list(payload["groups"])}
    (work / "motion_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
