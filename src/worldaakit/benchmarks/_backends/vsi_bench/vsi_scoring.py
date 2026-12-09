#!/usr/bin/env python3
"""Answer-isolated VSI-Bench integrity checks and dual-protocol scoring."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable


MCA_TYPES = {
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
}
NA_TYPES = {
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
}
RAW_TYPES = MCA_TYPES | NA_TYPES
OFFICIAL_THRESHOLDS = tuple(0.5 + index * (0.95 - 0.5) / 10 for index in range(11))
PAPER_THRESHOLDS = tuple(0.5 + index * 0.05 for index in range(10))
# NVIDIA's released cal_scores.py uses int((.95-.5)/.05 + 2).
# In Python this is int(10.999999999999998), i.e. 10, not 11.
# Retain the legacy protocol above for reproducing already saved results.
NVIDIA_SOURCE_THRESHOLD_COUNT = int((0.95 - 0.5) / 0.05 + 2)
NVIDIA_SOURCE_THRESHOLDS = tuple(
    0.5 + index * ((0.95 - 0.5) / (NVIDIA_SOURCE_THRESHOLD_COUNT - 1))
    for index in range(NVIDIA_SOURCE_THRESHOLD_COUNT)
)


class IntegrityError(ValueError):
    """Raised before scoring when prediction membership is invalid."""


@dataclass(frozen=True)
class IntegrityReport:
    expected_count: int
    prediction_count: int
    missing_ids: tuple[Any, ...]
    duplicate_ids: tuple[Any, ...]
    unknown_ids: tuple[Any, ...]

    @property
    def passed(self) -> bool:
        return not (self.missing_ids or self.duplicate_ids or self.unknown_ids)


def official_token(prediction: Any) -> str:
    if prediction is None:
        return ""
    return str(prediction).split(" ")[0].rstrip(".").strip()


def audit_token(prediction: Any) -> str:
    if prediction is None:
        return ""
    tokens = str(prediction).strip().split()
    return tokens[0].rstrip(".,;:") if tokens else ""


def to_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def mra(
    prediction: Any,
    target: Any,
    *,
    thresholds: tuple[float, ...],
    inclusive: bool,
    source_distance: bool = False,
) -> float:
    pred_value = to_float(official_token(prediction))
    target_value = to_float(target)
    if pred_value is None or target_value is None:
        return 0.0
    if source_distance:
        relative_error = (abs(pred_value - target_value) if target_value == 0
                          else abs((pred_value - target_value) / target_value))
    else:
        if target_value == 0:
            return 0.0
        relative_error = abs(pred_value - target_value) / target_value
    decisions = [
        relative_error <= 1 - threshold
        if inclusive
        else relative_error < 1 - threshold
        for threshold in thresholds
    ]
    return sum(decisions) / len(decisions)


def raw_score(
    question_type: str, prediction: Any, target: Any, protocol: str
) -> float:
    if question_type in MCA_TYPES:
        return float(official_token(prediction).lower() == str(target).lower())
    if question_type not in NA_TYPES:
        raise ValueError(f"unknown question type: {question_type}")
    if protocol == "nvidia_source_10pt_le":
        return mra(prediction, target, thresholds=NVIDIA_SOURCE_THRESHOLDS,
                   inclusive=True, source_distance=True)
    if protocol == "official_code_11pt_le":
        return mra(
            prediction,
            target,
            thresholds=OFFICIAL_THRESHOLDS,
            inclusive=True,
        )
    if protocol == "paper_formula_10pt_lt":
        return mra(
            prediction,
            target,
            thresholds=PAPER_THRESHOLDS,
            inclusive=False,
        )
    raise ValueError(f"unknown score protocol: {protocol}")


def validate_membership(
    expected_ids: Iterable[Any], prediction_rows: list[dict[str, Any]]
) -> IntegrityReport:
    expected = list(expected_ids)
    expected_set = set(expected)
    prediction_ids = [row.get("id") for row in prediction_rows]
    prediction_counter = Counter(prediction_ids)
    duplicates = tuple(
        sorted((item for item, count in prediction_counter.items() if count > 1), key=str)
    )
    prediction_set = set(prediction_ids)
    missing = tuple(item for item in expected if item not in prediction_set)
    unknown = tuple(sorted(prediction_set - expected_set, key=str))
    report = IntegrityReport(
        expected_count=len(expected),
        prediction_count=len(prediction_rows),
        missing_ids=missing,
        duplicate_ids=duplicates,
        unknown_ids=unknown,
    )
    if not report.passed:
        raise IntegrityError(
            "prediction membership failed: "
            f"missing={list(missing[:20])} duplicate={list(duplicates[:20])} "
            f"unknown={list(unknown[:20])}"
        )
    return report


def validate_prediction_metadata(
    prediction_rows: list[dict[str, Any]],
    *,
    selection_id: str,
    protocol_id: str | None = None,
    config_sha256: str | None = None,
) -> None:
    for row in prediction_rows:
        if row.get("selection_id") != selection_id:
            raise IntegrityError(
                f"ID {row.get('id')} selection_id={row.get('selection_id')!r}; "
                f"expected {selection_id!r}"
            )
        if protocol_id is not None and row.get("protocol_id") != protocol_id:
            raise IntegrityError(
                f"ID {row.get('id')} protocol_id={row.get('protocol_id')!r}; "
                f"expected {protocol_id!r}"
            )
        if config_sha256 is not None and row.get("config_sha256") != config_sha256:
            raise IntegrityError(
                f"ID {row.get('id')} config_sha256 mismatch"
            )


def _top_level(raw_type: str) -> str:
    return (
        "object_rel_direction"
        if raw_type.startswith("object_rel_direction_")
        else raw_type
    )


def aggregate(
    answers: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    score_protocol: str,
) -> dict[str, Any]:
    if any(answer["question_type"] not in RAW_TYPES for answer in answers):
        raise ValueError("answers include unknown question types")
    validate_membership((answer["id"] for answer in answers), predictions)
    prediction_by_id = {row["id"]: row for row in predictions}
    raw_values: dict[str, list[float]] = defaultdict(list)
    parser_disagreements: list[Any] = []
    invalid_ids: list[Any] = []

    per_sample: list[dict[str, Any]] = []
    for answer in answers:
        prediction = prediction_by_id[answer["id"]].get("prediction")
        raw_type = answer["question_type"]
        value = raw_score(raw_type, prediction, answer["ground_truth"], score_protocol)
        raw_values[raw_type].append(value)
        if official_token(prediction) != audit_token(prediction):
            parser_disagreements.append(answer["id"])
        if raw_type in MCA_TYPES:
            invalid = official_token(prediction).upper() not in {"A", "B", "C", "D"}
        else:
            invalid = to_float(official_token(prediction)) is None
        if invalid:
            invalid_ids.append(answer["id"])
        per_sample.append(
            {
                "id": answer["id"],
                "question_type": raw_type,
                "score": value,
                "invalid": invalid,
            }
        )

    raw_scores = {
        raw_type: sum(values) / len(values) for raw_type, values in raw_values.items()
    }
    task_scores: dict[str, float] = {}
    for raw_type, value in raw_scores.items():
        if not raw_type.startswith("object_rel_direction_"):
            task_scores[_top_level(raw_type)] = value
    direction_keys = [
        "object_rel_direction_easy",
        "object_rel_direction_medium",
        "object_rel_direction_hard",
    ]
    if all(key in raw_scores for key in direction_keys):
        task_scores["object_rel_direction"] = (
            sum(raw_scores[key] for key in direction_keys) / 3
        )
    expected_tasks = {
        "object_counting",
        "object_abs_distance",
        "object_size_estimation",
        "room_size_estimation",
        "object_rel_distance",
        "object_rel_direction",
        "route_planning",
        "obj_appearance_order",
    }
    if set(task_scores) != expected_tasks:
        raise ValueError(
            f"top-level task mismatch: missing={expected_tasks - set(task_scores)} "
            f"unknown={set(task_scores) - expected_tasks}"
        )
    overall = sum(task_scores.values()) / len(task_scores)
    return {
        "score_protocol": score_protocol,
        "sample_count": len(answers),
        "invalid_count": len(invalid_ids),
        "invalid_ids": invalid_ids,
        "parser_disagreement_count": len(parser_disagreements),
        "parser_disagreement_ids": parser_disagreements,
        "raw_type_scores": {
            key: value * 100 for key, value in sorted(raw_scores.items())
        },
        "task_scores": {
            key: value * 100 for key, value in sorted(task_scores.items())
        },
        "overall": overall * 100,
        "per_sample": per_sample,
    }
