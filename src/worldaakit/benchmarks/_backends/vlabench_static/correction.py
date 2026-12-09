"""Versioned local correction for upstream VLABench's total and ID types.

Keep the vendored upstream implementation intact for historical replay.
Only the two documented entity-ID fields are normalized, on copies.
"""

from copy import deepcopy

WEIGHTS = dict(
    skill_match_score=0.4,
    entity_match_score=0.4,
    skill_with_entity_match_score=0.1,
    exact_match_score=0.1,
)
PROTOCOL = "vlabench-four-metrics-string-entity-ids-v2"


def normalize_entity_ids(sequence):
    result = deepcopy(sequence)
    for item in result:
        for key in ("target_entity_name", "target_container_name"):
            value = item.get("params", {}).get(key)
            if value is not None:
                # Preserve Python's existing 7 == 7.0 ID equivalence.
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                item["params"][key] = str(value)
    return result


def corrected_score(scorer, standard, predicted, dependency):
    scores = scorer(
        normalize_entity_ids(standard),
        normalize_entity_ids(predicted),
        dependency=dependency,
    )
    scores["total_score"] = sum(scores[key] * weight for key, weight in WEIGHTS.items())
    return scores
