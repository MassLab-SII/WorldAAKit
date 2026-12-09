from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

from .answer_parser import parse_choice


class ScoreValidationError(ValueError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__(
            "prediction set mismatch: "
            f"missing={len(report['missing_ids'])}, "
            f"duplicates={len(report['duplicate_ids'])}, "
            f"unknown={len(report['unknown_ids'])}"
        )


def prediction_id(record: dict[str, Any]) -> str:
    if "sample_id" in record:
        return str(record["sample_id"])
    if "idx" in record:
        return str(record["idx"])
    raise ValueError("prediction has neither sample_id nor idx")


def normalized_prediction(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    normalized["sample_id"] = prediction_id(record)
    if "raw_output" not in normalized:
        normalized["raw_output"] = normalized.get("answer")
    if "parsed_choice" not in normalized:
        normalized.update(parse_choice(normalized.get("raw_output")))
    return normalized


def _metric(correct: int, total: int) -> dict[str, float | int]:
    return {
        "accuracy": correct / total * 100.0 if total else 0.0,
        "correct": correct,
        "total": total,
    }


def _group_metrics(
    pairs: Iterable[tuple[dict[str, Any], dict[str, Any]]],
    field: str,
    correct_field: str,
) -> dict[str, dict[str, float | int]]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for prediction, truth in pairs:
        key = str(truth.get(field, "unknown"))
        counts[key][1] += 1
        if prediction[correct_field]:
            counts[key][0] += 1
    return {
        key: _metric(values[0], values[1])
        for key, values in sorted(counts.items())
    }


def _official_correct(raw_output: Any, expected: str) -> bool:
    if raw_output is None:
        return False
    answer = str(raw_output).strip()
    return answer == expected or answer.startswith(expected)


def compare_official_strict_views(
    predictions: list[dict[str, Any]],
    canonical_truth: list[dict[str, Any]],
    official_truth: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    official_by_id = {str(item["idx"]): item for item in official_truth}
    canonical_ids = {str(item["idx"]) for item in canonical_truth}
    if canonical_ids != set(official_by_id):
        raise ValueError("canonical and official ground-truth ID sets differ")
    prediction_by_id = {
        item["sample_id"]: item
        for item in (normalized_prediction(record) for record in predictions)
    }
    differences: list[dict[str, Any]] = []
    for canonical in canonical_truth:
        sample_id = str(canonical["idx"])
        prediction = prediction_by_id.get(
            sample_id,
            {"raw_output": None, "parsed_choice": None},
        )
        canonical_expected = str(canonical["answer"]).strip().upper()
        official_expected = str(official_by_id[sample_id]["answer"])
        strict_ok = prediction.get("parsed_choice") == canonical_expected
        official_ok = _official_correct(
            prediction.get("raw_output"), official_expected
        )
        if official_ok != strict_ok:
            differences.append(
                {
                    "sample_id": sample_id,
                    "raw_output": prediction.get("raw_output"),
                    "parsed_choice": prediction.get("parsed_choice"),
                    "canonical_expected": canonical_expected,
                    "official_expected": official_expected,
                    "official_correct": official_ok,
                    "strict_correct": strict_ok,
                }
            )
    return differences


def score_records(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    strict_audit: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    truth_by_id: dict[str, dict[str, Any]] = {}
    truth_duplicates: list[str] = []
    for truth in ground_truth:
        sample_id = str(truth["idx"])
        if sample_id in truth_by_id:
            truth_duplicates.append(sample_id)
        truth_by_id[sample_id] = truth
    if truth_duplicates:
        raise ValueError(f"ground truth has duplicate IDs: {truth_duplicates[:10]}")

    normalized = [normalized_prediction(record) for record in predictions]
    counts = Counter(record["sample_id"] for record in normalized)
    duplicate_ids = sorted(key for key, value in counts.items() if value > 1)
    prediction_ids = set(counts)
    truth_ids = set(truth_by_id)
    missing_ids = sorted(truth_ids - prediction_ids)
    unknown_ids = sorted(prediction_ids - truth_ids)
    integrity = {
        "prediction_count": len(normalized),
        "expected_count": len(ground_truth),
        "id_set_match": not duplicate_ids and not missing_ids and not unknown_ids,
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "unknown_ids": unknown_ids,
    }
    if strict_audit and not integrity["id_set_match"]:
        raise ScoreValidationError(integrity)

    unique_known: dict[str, dict[str, Any]] = {}
    for record in normalized:
        sample_id = record["sample_id"]
        if sample_id in truth_by_id and sample_id not in unique_known:
            unique_known[sample_id] = record

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    official_correct = 0
    strict_correct = 0
    differences: list[dict[str, Any]] = []
    invalid_count = 0
    ambiguous_count = 0
    prediction_distribution: Counter[str] = Counter()
    label_distribution: Counter[str] = Counter()

    for truth in ground_truth:
        sample_id = str(truth["idx"])
        prediction = unique_known.get(
            sample_id,
            {
                "sample_id": sample_id,
                "raw_output": None,
                "parsed_choice": None,
                "parse_status": "invalid",
            },
        )
        expected_raw = str(truth["answer"])
        expected = expected_raw.strip().upper()
        official_ok = _official_correct(prediction.get("raw_output"), expected_raw)
        strict_ok = (
            expected in {"A", "B", "C", "D"}
            and prediction.get("parsed_choice") == expected
        )
        enriched = dict(prediction)
        enriched["_official_correct"] = official_ok
        enriched["_strict_correct"] = strict_ok
        pairs.append((enriched, truth))
        official_correct += int(official_ok)
        strict_correct += int(strict_ok)
        status = prediction.get("parse_status", "invalid")
        invalid_count += int(status == "invalid")
        ambiguous_count += int(status == "ambiguous")
        prediction_distribution[str(prediction.get("parsed_choice"))] += 1
        label_distribution[expected] += 1
        if official_ok != strict_ok:
            differences.append(
                {
                    "sample_id": sample_id,
                    "raw_output": prediction.get("raw_output"),
                    "parsed_choice": prediction.get("parsed_choice"),
                    "expected": expected,
                    "official_correct": official_ok,
                    "strict_correct": strict_ok,
                }
            )

    total = len(ground_truth)
    result: dict[str, Any] = {
        "run_id": run_id,
        **integrity,
        "invalid_answer_count": invalid_count,
        "ambiguous_answer_count": ambiguous_count,
        "official_accuracy": official_correct / total * 100.0 if total else 0.0,
        "official_correct": official_correct,
        "strict_accuracy": strict_correct / total * 100.0 if total else 0.0,
        "strict_correct": strict_correct,
        "domain_metrics": _group_metrics(pairs, "task_type", "_strict_correct"),
        "subtype_metrics": _group_metrics(pairs, "sub_type", "_strict_correct"),
        "ability_metrics": _group_metrics(pairs, "ability_type", "_strict_correct"),
        "mode_metrics": _group_metrics(pairs, "mode", "_strict_correct"),
        "official_domain_metrics": _group_metrics(
            pairs, "task_type", "_official_correct"
        ),
        "official_subtype_metrics": _group_metrics(
            pairs, "sub_type", "_official_correct"
        ),
        "official_ability_metrics": _group_metrics(
            pairs, "ability_type", "_official_correct"
        ),
        "official_mode_metrics": _group_metrics(
            pairs, "mode", "_official_correct"
        ),
        "prediction_distribution": dict(sorted(prediction_distribution.items())),
        "label_distribution": dict(sorted(label_distribution.items())),
        "official_strict_difference_count": len(differences),
        "official_strict_differences": differences,
    }
    return result
