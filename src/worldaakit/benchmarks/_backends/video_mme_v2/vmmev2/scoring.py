"""Official-compatible and strict-audit Video-MME-v2 scoring."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .constants import FULL_SELECTION, PAPER_ANCHORS
from .data_audit import normalize_structure, question_number
from .utils import atomic_write_json, load_jsonl, read_json


ANSWER_PREFIXES = [
    "Final Answer:",
    "The best answer is",
    "The correct answer is",
    "The answer is",
    "The answer",
    "The best option is",
    "The correct option is",
    "Best answer:",
    "Best option:",
    "Answer:",
    "Option:",
]


def official_extract(raw_output: Any) -> str:
    text = "" if raw_output is None else str(raw_output).strip()
    for prefix in ANSWER_PREFIXES:
        text = text.replace(prefix, "")
    if len(text.split()) > 10 and not re.search("[A-H]", text):
        return ""
    match = re.search(r"[A-H]", text)
    return match.group(0) if match else ""


def strict_extract(raw_output: Any) -> str:
    text = "" if raw_output is None else str(raw_output).strip()
    pattern = (
        r"^(?:(?:Final\s+Answer|Answer|Option|The\s+(?:best|correct)\s+"
        r"(?:answer|option)|The\s+answer)\s*(?:is|:)?\s*)?"
        r"[\(\[]?([A-H])[\)\]\.\s]*$"
    )
    match = re.fullmatch(pattern, text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else ""


def relevance_score(scores: Iterable[int]) -> float:
    count = sum(int(bool(value)) for value in scores)
    return {0: 0.0, 1: 6.25, 2: 25.0, 3: 56.25, 4: 100.0}[count]


def official_logic_score(scores: Iterable[int], structure: Any) -> float:
    values = [int(bool(value)) for value in scores]
    parsed = ast.literal_eval(str(structure)) if isinstance(structure, str) else structure
    last_correct_idx = -1
    for index, value in enumerate(values):
        if value:
            last_correct_idx = index
        else:
            break
    if parsed == [1, 2, 3, 4]:
        score_map = {0: 0.0, 1: 6.25, 2: 25.0, 3: 56.25, 4: 100.0}
    elif parsed == [1, [2, 3], 4]:
        score_map = {0: 0.0, 1: 100 / 12, 2: 400 / 12, 3: 700 / 12, 4: 100.0}
        if last_correct_idx == 0 and values[2]:
            last_correct_idx += 1
    elif parsed == [[1, 2], 3, 4]:
        score_map = {0: 0.0, 1: 10.0, 2: 20.0, 3: 50.0, 4: 100.0}
        if last_correct_idx == -1 and values[1]:
            last_correct_idx += 1
    else:
        raise ValueError(f"unknown logic structure: {parsed!r}")
    return score_map.get(last_correct_idx + 1, 0.0)


def sensitivity_logic_score(scores: Iterable[int], structure: Any) -> float:
    """Dependency-aware alternative used only in the sensitivity namespace."""
    q1, q2, q3, q4 = [int(bool(value)) for value in scores]
    parsed = ast.literal_eval(str(structure)) if isinstance(structure, str) else structure
    if parsed == [1, 2, 3, 4]:
        reachable = [q1, q1 and q2, q1 and q2 and q3, q1 and q2 and q3 and q4]
        return relevance_score(reachable)
    if parsed == [1, [2, 3], 4]:
        parallel_pass = bool(q1 and (q2 or q3))
        points = q1 * 1 + (q1 and q2) * 3 + (q1 and q3) * 3 + (parallel_pass and q4) * 5
        return float(points) / 12 * 100
    if parsed == [[1, 2], 3, 4]:
        parallel_pass = bool(q1 or q2)
        q3_reachable = bool(parallel_pass and q3)
        points = q1 * 1 + q2 * 1 + q3_reachable * 3 + (q3_reachable and q4) * 5
        return float(points) / 10 * 100
    raise ValueError(f"unknown logic structure: {parsed!r}")


def _prediction_map(predictions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for record in predictions:
        question_id = str(record.get("question_id", ""))
        if question_id in result:
            duplicates.append(question_id)
        result[question_id] = record
    if duplicates:
        raise ValueError(f"duplicate prediction question_id values: {sorted(set(duplicates))[:10]}")
    return result


def validate_prediction_contract(
    ground_truth: pd.DataFrame,
    predictions: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    expected_ids = [str(value) for value in manifest["question_ids"]]
    ground_truth_ids = ground_truth["question_id"].astype(str).tolist()
    if ground_truth_ids != expected_ids:
        raise ValueError("ground truth order/IDs do not match selection manifest")
    prediction_ids = [str(record.get("question_id", "")) for record in predictions]
    duplicates = sorted({value for value in prediction_ids if prediction_ids.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate prediction IDs: {duplicates[:10]}")
    missing = sorted(set(expected_ids) - set(prediction_ids))
    unknown = sorted(set(prediction_ids) - set(expected_ids))
    if missing or unknown:
        raise ValueError(
            f"prediction coverage mismatch: missing={missing[:10]} ({len(missing)}), "
            f"unknown={unknown[:10]} ({len(unknown)})"
        )
    if len(predictions) != len(expected_ids):
        raise ValueError("prediction row count differs from selection manifest")


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def compute_metrics(scored: pd.DataFrame, score_column: str) -> dict[str, Any]:
    question_correct = [int(value == 1) for value in scored[score_column]]
    avg_acc = _mean(question_correct) * 100
    group_ratings: list[dict[str, Any]] = []
    for video_id, group in scored.groupby("video_id", sort=False):
        ordered = group.assign(
            _question_number=group["question_id"].astype(str).map(question_number)
        ).sort_values("_question_number")
        if len(ordered) != 4:
            raise ValueError(f"video {video_id} does not have four questions")
        q4 = ordered.iloc[-1]
        scores = [int(value == 1) for value in ordered[score_column]]
        group_type = str(q4["group_type"])
        if group_type == "relevance":
            primary = relevance_score(scores)
            sensitivity = primary
        elif group_type == "logic":
            primary = official_logic_score(scores, q4["group_structure"])
            sensitivity = sensitivity_logic_score(scores, q4["group_structure"])
        else:
            raise ValueError(f"unknown group type: {group_type!r}")
        group_ratings.append(
            {
                "video_id": str(video_id),
                "group_type": group_type,
                "group_structure": normalize_structure(q4["group_structure"]),
                "level": str(q4["level"]),
                "second_head": str(q4["second_head"]),
                "third_head": str(q4["third_head"]),
                "official_primary": primary,
                "sensitivity": sensitivity,
            }
        )
    groups = pd.DataFrame(group_ratings)

    def grouped_mean(frame: pd.DataFrame, by: str, value: str) -> dict[str, float]:
        return {
            str(key): float(part[value].mean())
            for key, part in frame.groupby(by, sort=True)
        }

    question_accuracy = {
        "group_type": {
            str(key): float(part[score_column].eq(1).mean() * 100)
            for key, part in scored.groupby("group_type", sort=True)
        },
        "level": {
            str(key): float(part[score_column].eq(1).mean() * 100)
            for key, part in scored.groupby("level", sort=True)
        },
        "second_head": {
            str(key): float(part[score_column].eq(1).mean() * 100)
            for key, part in scored.groupby("second_head", sort=True)
        },
        "third_head": {
            str(key): float(part[score_column].eq(1).mean() * 100)
            for key, part in scored.groupby("third_head", sort=True)
        },
    }
    primary_by_type = grouped_mean(groups, "group_type", "official_primary")
    primary_by_level = grouped_mean(groups, "level", "official_primary")
    return {
        "question_count": int(len(scored)),
        "group_count": int(len(groups)),
        "avg_acc": avg_acc,
        "non_lin": float(groups["official_primary"].mean()),
        "consistency": primary_by_type.get("relevance", 0.0),
        "coherence": primary_by_type.get("logic", 0.0),
        "L1": primary_by_level.get("1", 0.0),
        "L2": primary_by_level.get("2", 0.0),
        "L3": primary_by_level.get("3", 0.0),
        "official_primary": {
            "group_type": primary_by_type,
            "level": primary_by_level,
            "second_head": grouped_mean(groups, "second_head", "official_primary"),
            "third_head": grouped_mean(groups, "third_head", "official_primary"),
        },
        "sensitivity": {
            "non_lin": float(groups["sensitivity"].mean()),
            "group_type": grouped_mean(groups, "group_type", "sensitivity"),
            "level": grouped_mean(groups, "level", "sensitivity"),
            "second_head": grouped_mean(groups, "second_head", "sensitivity"),
            "third_head": grouped_mean(groups, "third_head", "sensitivity"),
        },
        "question_accuracy": question_accuracy,
        "parse_failure_count": int(scored[score_column.replace("_score", "_parsed")].eq("").sum()),
    }


def score_records(
    ground_truth: pd.DataFrame,
    predictions: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = ground_truth.copy()
    for column in ("video_id", "question_id", "answer", "level"):
        data[column] = data[column].astype(str)
    validate_prediction_contract(data, predictions, manifest)
    records = _prediction_map(predictions)
    raw_outputs = [records[question_id].get("raw_output", "") for question_id in data["question_id"]]
    data["raw_output"] = raw_outputs
    data["official_parsed"] = data["raw_output"].map(official_extract)
    data["strict_parsed"] = data["raw_output"].map(strict_extract)
    data["official_score"] = (
        data["official_parsed"].eq(data["answer"]).astype(int)
    )
    data["strict_score"] = data["strict_parsed"].eq(data["answer"]).astype(int)
    metrics = {
        "selection_id": manifest["selection_id"],
        "selection_sha256": manifest["selection_sha256"],
        "official_primary": compute_metrics(data, "official_score"),
        "strict_audit": compute_metrics(data, "strict_score"),
        "parser_disagreement_count": int(
            data["official_parsed"].ne(data["strict_parsed"]).sum()
        ),
    }
    return data, metrics


def compare_to_paper(
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    protocol_id: str,
) -> dict[str, Any]:
    if manifest.get("selection_id") != FULL_SELECTION or not manifest.get(
        "eligible_for_paper_comparison", False
    ):
        raise ValueError("paper comparison is permitted only for full3200")
    primary = metrics["official_primary"]
    if primary["question_count"] != 3200 or primary["group_count"] != 800:
        raise ValueError("paper comparison requires 3,200 questions and 800 groups")
    if protocol_id not in PAPER_ANCHORS:
        raise ValueError(f"no paper anchor for protocol: {protocol_id}")
    anchor = PAPER_ANCHORS[protocol_id]
    rows = []
    for metric in ("non_lin", "L1", "L2", "L3", "consistency", "coherence", "avg_acc"):
        reproduced = float(primary[metric])
        paper = float(anchor[metric])
        rows.append(
            {
                "metric": metric,
                "paper": paper,
                "reproduced": reproduced,
                "delta": reproduced - paper,
                "absolute_delta": abs(reproduced - paper),
            }
        )
    overall_deltas = [
        row["absolute_delta"] for row in rows if row["metric"] in {"non_lin", "avg_acc"}
    ]
    level_deltas = [
        row["absolute_delta"] for row in rows if row["metric"] in {"L1", "L2", "L3"}
    ]
    if max(overall_deltas) <= 1.0:
        band = "high_agreement"
    elif max(overall_deltas) <= 2.5 and max(level_deltas) <= 3.0:
        band = "functional_acceptable_investigation_required"
    else:
        band = "pause_near_reproduction_and_investigate"
    return {"protocol_id": protocol_id, "band": band, "metrics": rows}


def read_predictions(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return load_jsonl(path)
    if path.suffix in {".tsv", ".csv"}:
        separator = "\t" if path.suffix == ".tsv" else ","
        frame = pd.read_csv(path, sep=separator)
        output_column = "raw_output" if "raw_output" in frame else "prediction"
        return [
            {
                "question_id": str(row["question_id"]),
                "raw_output": row.get(output_column, ""),
            }
            for _, row in frame.iterrows()
        ]
    raise ValueError(f"unsupported prediction format: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-id")
    args = parser.parse_args()
    ground_truth = pd.read_parquet(args.ground_truth)
    manifest = read_json(args.manifest)
    selected = ground_truth[
        ground_truth["question_id"].astype(str).isin(set(manifest["question_ids"]))
    ].copy()
    scored, metrics = score_records(selected, read_predictions(args.predictions), manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output_dir / "scored_predictions.tsv", sep="\t", index=False)
    atomic_write_json(args.output_dir / "metrics.json", metrics)
    if args.protocol_id:
        comparison = compare_to_paper(metrics, manifest, args.protocol_id)
        atomic_write_json(args.output_dir / "paper_comparison.json", comparison)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

