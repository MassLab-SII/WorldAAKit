"""Aggregate saved available-sample Qwen and motion tables with the official RBench formula."""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path


from worldaakit.benchmarks._backends.rbench.official import (
    EMBODIMENTS as GROUPS, EMBODIMENT_METRICS as METRICS, TASKS, REVISION,
    prompts, expected_names, validate_scores, normalized_task_mean, sha256,
)


def sha(path):
    return sha256(path)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def stage_csv(source, target, names, original_indices, metric):
    rows = validate_scores(source, expected_names(metric, names), metric=metric)
    if metric == METRICS[0] and any(not row.get("option", "").strip() for row in rows):
        raise ValueError("stability options are required for official penalties")
    remap = {}
    if metric == METRICS[0]:
        for index, name in enumerate(names, 1):
            remap[f"{index:04d}.jpeg"] = original_indices[name]
    else:
        remap = original_indices
    if set(row["name"] for row in rows) != set(remap):
        raise ValueError(f"Qwen names mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "name": remap[row["name"]]})


def combine(*, summary, manifest_path, motion_dir, output, repo, data):
    SUMMARY, MANIFEST, MOTION, OUTPUT, REPO = map(Path, (summary, manifest_path, motion_dir, output, repo))
    if subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("ReVidgen checkout must use " + REVISION)
    qwen = json.loads(SUMMARY.read_text())
    manifest = json.loads(MANIFEST.read_text())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", qwen["model"]):
        raise ValueError("invalid model export name")
    if qwen["denominator"] != manifest["denominator"] or not 0 < qwen["denominator"] <= 650:
        raise ValueError("Unexpected available denominator")
    if set(qwen["excluded_cases"]) != set(manifest["excluded"]):
        raise ValueError("Excluded-case mismatch")
    for entry in qwen["score_sources"].values():
        path = Path(entry["path"])
        if sha(path) != entry["sha256"]:
            raise ValueError("Qwen score source changed: " + str(path))
    official = {row["name"]: group for group in (*TASKS, *GROUPS) for row in prompts(data, group)}
    included = [row["case_id"] for row in manifest["included"]]
    excluded = manifest["excluded"]
    if (len(included) != manifest["denominator"] or len(set(included)) != len(included)
            or len(set(excluded)) != len(excluded) or set(included) & set(excluded)
            or set(included) | set(excluded) != set(official)
            or any(official.get(row["case_id"]) != row["group"] for row in manifest["included"])):
        raise ValueError("available/excluded cases must partition all 650 official inputs")
    if not all(any(row["group"] == group for row in manifest["included"]) for group in (*TASKS, *GROUPS)):
        raise ValueError("nine-category aggregation requires samples in every group")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evidence = {"source_manifest_sha256": sha(MANIFEST), "qwen_summary_sha256": sha(SUMMARY),
                "official_summarizer_sha256": sha(REPO / "eval/4_embodiments/8_summarize_robot_results.py"),
                "groups": {}}
    robot_scores = {}
    for group in GROUPS:
        work = MOTION / group
        motion = work / "motion/results.json"
        recorded = json.loads((work / "motion_evidence.json").read_text())
        if recorded.get("upstream_commit") != REVISION or recorded["source_manifest_sha256"] != sha(MANIFEST) or recorded["motion_results_sha256"] != sha(motion):
            raise ValueError("Motion source changed: " + group)
        available = [row["case_id"] for row in manifest["included"] if row["group"] == group]
        originals = prompts(data, group)
        indices = {row["name"]: f"{index:04d}" for index, row in enumerate(originals, 1) if row["name"] in available}
        if available != list(indices) or len(available) != recorded["count"]:
            raise ValueError("Motion/Qwen input mismatch: " + group)
        rows = json.loads(motion.read_text())
        if len(rows) != len(available) or {row["index"] for row in rows} != set(indices.values()):
            raise ValueError("Motion row mismatch: " + group)
        for row in rows:
            for field in ("perceptible_amplitude_robotic_manipulator", "motion_smoothness_score"):
                if not isinstance(row.get(field), (float, int)) or not math.isfinite(row[field]):
                    raise ValueError("Invalid motion score: " + group + "/" + field)
        destination = OUTPUT / "results/4_embodiments" / qwen["model"] / group
        (destination / "motion").mkdir(parents=True, exist_ok=True)
        shutil.copy2(motion, destination / "motion/results.json")
        for metric in METRICS:
            source = Path(qwen["score_sources"][group + "/" + metric]["path"])
            stage_csv(source, destination / "VQA/qwen_local" / metric / "results.csv", available, indices, metric)
        subprocess.run([sys.executable, str(REPO / "eval/4_embodiments/8_summarize_robot_results.py"),
                        "--i2v_model_name", qwen["model"], "--robot_type", group,
                        "--qwen_eval_name", "qwen_local"], cwd=OUTPUT, check=True)
        scored = read_csv(destination / "score_summary_penalized_qwen.csv")
        if len(scored) != len(available)+1 or scored[-1]["name"] != "MEAN" or {r["name"] for r in scored[:-1]} != set(indices.values()):
            raise ValueError("Official summarizer row mismatch: " + group)
        if not all(math.isfinite(float(row[key])) for row in scored for key in ("Task_Completion", "Visual_Quality")):
            raise ValueError("non-finite official scores: " + group)
        robot_scores[group] = (float(scored[-1]["Task_Completion"]) + float(scored[-1]["Visual_Quality"])) / 2
        evidence["groups"][group] = {"count": len(available), "motion_sha256": sha(motion),
                                      "penalized_csv_sha256": sha(destination / "score_summary_penalized_qwen.csv")}
    task_scores = {}
    for group in TASKS:
        names = [row["case_id"] for row in manifest["included"] if row["group"] == group]
        rows = validate_scores(qwen["score_sources"][group]["path"], names, metric=group)
        task_scores[group] = normalized_task_mean(rows)
    result = {"model": qwen["model"], "denominator": manifest["denominator"], "coverage": manifest["denominator"] / 650, "official_inputs": 650,
              "excluded_cases": qwen["excluded_cases"], "resized_input_count": qwen.get("resized_input_count", 0),
              "generation_replicates": 1, "task_scores": task_scores,
              "embodiment_scores": robot_scores,
              "available_nine_category_avg": (sum(task_scores.values())+sum(robot_scores.values()))/9,
              "metrics_complete_for_available_videos": True,
              "official_full_leaderboard_score_available": False}
    (OUTPUT / "partial_full_summary.json").write_text(json.dumps(result, indent=2))
    (OUTPUT / "aggregation_evidence.json").write_text(json.dumps(evidence, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("summary", "manifest", "motion", "output", "repo", "data"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    result = combine(summary=args.summary, manifest_path=args.manifest, motion_dir=args.motion,
                     output=args.output, repo=args.repo, data=args.data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
