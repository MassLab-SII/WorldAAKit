from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from .audit import base_question_type


class IntegrityError(ValueError):
    """Prediction membership does not match the selection contract."""


UnitId = tuple[int, int, int | None]


@dataclass(frozen=True)
class ExpectedUnit:
    scene_index: int
    question_id: int
    choice_id: int | None
    question_type: str
    answer: Any


def expected_units(
    ground_truth: list[dict[str, Any]],
) -> tuple[list[UnitId], dict[UnitId, ExpectedUnit]]:
    order: list[UnitId] = []
    units: dict[UnitId, ExpectedUnit] = {}
    for scene in ground_truth:
        scene_index = int(scene["scene_index"])
        for question in scene["questions"]:
            question_id = int(question["question_id"])
            question_type = base_question_type(question["question_type"])
            choices = question.get("choices", [])
            if question_type == "descriptive":
                unit_id = (scene_index, question_id, None)
                answer = question.get("answer")
                candidates = [(unit_id, answer)]
            else:
                candidates = [
                    (
                        (scene_index, question_id, int(choice["choice_id"])),
                        choice.get("answer"),
                    )
                    for choice in choices
                ]
            for unit_id, answer in candidates:
                if unit_id in units:
                    raise IntegrityError(f"duplicate ground-truth unit {unit_id}")
                order.append(unit_id)
                units[unit_id] = ExpectedUnit(
                    scene_index=scene_index,
                    question_id=question_id,
                    choice_id=unit_id[2],
                    question_type=question_type,
                    answer=answer,
                )
    return order, units


def record_unit_id(record: dict[str, Any]) -> UnitId:
    required = ("scene_index", "question_id", "choice_id")
    missing = [key for key in required if key not in record]
    if missing:
        raise IntegrityError(f"record missing keys: {missing}")
    return (
        int(record["scene_index"]),
        int(record["question_id"]),
        None if record["choice_id"] is None else int(record["choice_id"]),
    )


def validate_records(
    ground_truth: list[dict[str, Any]],
    records: Iterable[dict[str, Any]],
) -> tuple[list[UnitId], dict[UnitId, ExpectedUnit], dict[UnitId, dict[str, Any]]]:
    order, units = expected_units(ground_truth)
    predictions: dict[UnitId, dict[str, Any]] = {}
    duplicates: list[UnitId] = []
    for record in records:
        unit_id = record_unit_id(record)
        if unit_id in predictions:
            duplicates.append(unit_id)
        predictions[unit_id] = record
    expected_ids = set(units)
    predicted_ids = set(predictions)
    missing = sorted(expected_ids - predicted_ids)
    unknown = sorted(predicted_ids - expected_ids)
    if duplicates or missing or unknown:
        raise IntegrityError(
            "prediction integrity failure: "
            f"missing={len(missing)} {missing[:3]}, "
            f"duplicate={len(duplicates)} {duplicates[:3]}, "
            f"unknown={len(unknown)} {unknown[:3]}"
        )
    return order, units, predictions


def score_records(
    ground_truth: list[dict[str, Any]],
    records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    order, units, predictions = validate_records(ground_truth, records)
    correct_by_type: Counter[str] = Counter()
    total_by_type: Counter[str] = Counter()
    invalid_by_type: Counter[str] = Counter()
    question_flags: dict[tuple[int, int], list[bool]] = defaultdict(list)
    question_types: dict[tuple[int, int], str] = {}

    for unit_id in order:
        expected = units[unit_id]
        record = predictions[unit_id]
        predicted_answer = record.get("parsed_answer")
        valid = (
            isinstance(predicted_answer, str)
            and bool(predicted_answer)
            and predicted_answer != "error"
        )
        if expected.choice_id is not None:
            valid = valid and predicted_answer in {"correct", "wrong"}
        if not valid:
            invalid_by_type[expected.question_type] += 1
        correct = valid and predicted_answer == expected.answer
        correct_by_type[expected.question_type] += int(correct)
        total_by_type[expected.question_type] += 1
        question_key = (expected.scene_index, expected.question_id)
        question_flags[question_key].append(bool(correct))
        question_types[question_key] = expected.question_type

    question_correct: Counter[str] = Counter()
    question_total: Counter[str] = Counter()
    for question_key, flags in question_flags.items():
        kind = question_types[question_key]
        question_correct[kind] += int(all(flags))
        question_total[kind] += 1

    def metric(correct: int, total: int) -> dict[str, Any]:
        return {
            "correct": correct,
            "total": total,
            "accuracy": (100.0 * correct / total) if total else None,
        }

    metrics = {
        "descriptive": metric(
            correct_by_type["descriptive"], total_by_type["descriptive"]
        )
    }
    for kind in ("explanatory", "predictive", "counterfactual"):
        metrics[kind] = {
            "per_option": metric(correct_by_type[kind], total_by_type[kind]),
            "per_question": metric(question_correct[kind], question_total[kind]),
        }
    return {
        "schema_version": "clevrer-official-compatible-score-v1",
        "unit_count": len(order),
        "question_count": len(question_flags),
        "invalid_answer_count": sum(invalid_by_type.values()),
        "invalid_answers_by_type": dict(sorted(invalid_by_type.items())),
        "metrics": metrics,
    }


