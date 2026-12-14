"""Answer-independent, reproducible subset selection shared by benchmarks with static inputs."""

from collections import OrderedDict
import hashlib
import json
import math
import random

VERSION = "qa-unit-ratio-v1"


def validate_options(options, available=("full",)):
    ratio = options.get("sample_ratio", 1.0)
    if (
        type(ratio) not in (int, float)
        or not math.isfinite(ratio)
        or not 0 < ratio <= 1
    ):
        raise ValueError("sample_ratio must be a finite number in (0, 1]")
    seed = options.get("sample_seed", 2024)
    if type(seed) is not int or seed < 0:
        raise ValueError("sample_seed must be a non-negative integer")
    selection = options.get("selection", "full")
    if selection not in available:
        raise ValueError(
            f"Unsupported selection {selection!r}; choose from {available}"
        )
    limit = options.get("limit")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if options.get("test_subset") and (ratio != 1 or selection != "full"):
        raise ValueError(
            "--test/test_subset cannot be combined with sample_ratio < 1 or a named selection; remove --test for subset evaluation"
        )


def id_hash(ids):
    return hashlib.sha256(
        json.dumps(
            [str(i) for i in ids], separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def groups(rows, unit_key=None):
    result = OrderedDict()
    for row in rows:
        key = str(unit_key(row) if unit_key else row["id"])
        result.setdefault(key, []).append(row)
    return result


def summary(full, candidates, selected, options, unit_key=None, unit="question"):
    full_ids = [str(r["id"]) for r in full]
    candidate_ids = [str(r["id"]) for r in candidates]
    selected_ids = [str(r["id"]) for r in selected]
    if len(set(full_ids)) != len(full_ids):
        raise ValueError("Duplicate candidate question IDs")
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Selection must be nonempty with unique IDs")
    if not set(selected_ids) <= set(candidate_ids) <= set(full_ids):
        raise ValueError("Selection is outside its parent split")
    return {
        "version": VERSION,
        "selection": options.get("selection", "full"),
        "sample_ratio": float(options.get("sample_ratio", 1.0)),
        "sample_seed": options.get("sample_seed", 2024),
        "unit": unit,
        "split_questions": len(full),
        "candidate_questions": len(candidates),
        "selected_questions": len(selected),
        "split_units": len(groups(full, unit_key)),
        "candidate_units": len(groups(candidates, unit_key)),
        "selected_units": len(groups(selected, unit_key)),
        "actual_question_ratio": len(selected) / len(full),
        "actual_unit_ratio_of_candidates": len(groups(selected, unit_key))
        / len(groups(candidates, unit_key)),
        "split_ids_sha256": id_hash(full_ids),
        "candidate_ids_sha256": id_hash(candidate_ids),
        "selected_ids_sha256": id_hash(selected_ids),
        "partial_dataset": set(selected_ids) != set(full_ids),
        "test_subset": bool(options.get("test_subset", False)),
        "limit": options.get("limit"),
    }


def select_rows(full, candidates, options, unit_key=None, unit="question"):
    """Sample floor(N * ratio) whole units (at least one), restore source order.

    limit is a question budget applied afterwards without splitting units. If the
    first selected unit exceeds the budget, it is retained so selection is nonempty.
    """
    grouped = groups(candidates, unit_key)
    if not grouped:
        raise ValueError("Cannot sample an empty split or preset")
    keys = list(grouped)
    ratio = options.get("sample_ratio", 1.0)
    count = max(1, math.floor(len(keys) * ratio))
    chosen = set(
        keys
        if ratio == 1
        else random.Random(options.get("sample_seed", 2024)).sample(keys, count)
    )
    limit = options.get("limit")
    if limit is not None:
        kept = set()
        used = 0
        for key in keys:
            if key not in chosen:
                continue
            size = len(grouped[key])
            if kept and used + size > limit:
                break
            kept.add(key)
            used += size
            if used >= limit:
                break
        chosen = kept
    selected = [
        row
        for row in candidates
        if str(unit_key(row) if unit_key else row["id"]) in chosen
    ]
    return selected, summary(full, candidates, selected, options, unit_key, unit)


def result_selection(cases):
    info = dict(cases[0].metadata.get("selection", {})) if cases else {}
    ids = [c.id for c in cases]
    info.update(
        scored_case_ids=ids, scored_questions=len(ids), scored_ids_sha256=id_hash(ids)
    )
    return info
