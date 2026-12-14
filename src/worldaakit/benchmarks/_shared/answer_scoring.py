from collections import defaultdict
import json
import re


def final_answer(raw):
    text = str(raw).strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        return ""
    return text


def parsed_json(value):
    if isinstance(value, (list, dict)):
        return value
    text = str(value).strip()
    if text.startswith("```"):
        text = re.sub("^```(?:json)?\\s*|\\s*```$", "", text)

    def unique_object(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = item
        return result

    def invalid_constant(token):
        raise ValueError("Non-finite JSON number: " + token)

    try:
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except (ValueError, TypeError):
        return None


def mean(values):
    return sum(values) / len(values) if values else None


def grouped(questions, scores, key):
    bins = defaultdict(list)
    for q, s in zip(questions, scores):
        bins[str(q["metadata"].get(key, "unknown"))].append(s)
    return {k: {"count": len(v), "score": 100 * mean(v)} for k, v in sorted(bins.items())}


def scoring_inputs(benchmark, questions, predictions):
    """Index one prediction per expected ID and record the scorer's coverage."""
    by_id = {str(row["id"]): row.get("prediction") for row in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Duplicate prediction IDs")
    expected = {q["id"] for q in questions}
    unknown = by_id.keys() - expected
    missing = expected - by_id.keys()
    if missing or unknown:
        raise ValueError(
            f"Prediction coverage mismatch: missing={len(missing)}, unknown={len(unknown)}"
        )
    if not questions:
        raise ValueError("No predictions to score")
    return by_id, {
        "benchmark": benchmark,
        "expected_questions": len(questions),
        "scored_questions": len(questions),
        "complete": True,
    }


def choice_accuracy(benchmark, questions, answers, predictions, parse, group_keys):
    by_id, result = scoring_inputs(benchmark, questions, predictions)
    scores = [float(parse(by_id[q["id"]]) == answers[q["id"]]["answer"]) for q in questions]
    result["accuracy"] = 100 * mean(scores)
    for key in group_keys:
        result["by_" + key] = grouped(questions, scores, key)
    return result
