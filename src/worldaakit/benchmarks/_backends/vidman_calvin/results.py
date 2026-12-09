"""Strict chain-level results and CALVIN's SR1..SR5 / average length."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from . import (
    CALVIN,
    CHAIN_LENGTH,
    MANIFEST_SHA256,
    POPULATION,
    SCHEMA,
    SOURCE_SHA256,
    VIDMAN,
    integer,
    sequence_manifest,
)


def _canonical_json(value):
    """Compare JSON values without Python's bool/int equality or key coercion."""
    active = set()

    def validate(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list or (
            type(item) is dict and all(type(key) is str for key in item)
        ):
            if id(item) in active:
                raise ValueError("CALVIN records must contain acyclic JSON values")
            active.add(id(item))
            for child in item.values() if type(item) is dict else item:
                validate(child)
            active.remove(id(item))
            return
        raise ValueError("CALVIN records must contain finite JSON values")

    validate(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def policy_fingerprint(value):
    """Identify the complete result-affecting model identity reported by its channel."""
    if not isinstance(value, dict) or not (isinstance(value.get("id"), str) and value["id"]):
        raise ValueError("CALVIN result must identify its model")
    if "version" in value and not (isinstance(value["version"], str) and value["version"]):
        raise ValueError("CALVIN model identity version must be a non-empty string")
    if "options" in value and not isinstance(value["options"], dict):
        raise ValueError("CALVIN model identity options must be an object")
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _reject_constant(value):
    raise ValueError(f"CALVIN results must use finite JSON values, found {value}")


def parse_result(path, *, definition):
    value = json.loads(
        Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    if not isinstance(value, dict):
        raise ValueError("VidMan/CALVIN result must be an object")  # noqa: TRY004 -- invalid external JSON
    # JSON's numeric grammar also accepts values such as 1e999 that overflow
    # Python floats without calling parse_constant.
    _canonical_json(value)
    expected = {
        "schema_version": SCHEMA,
        "vidman_revision": VIDMAN["revision"],
        "calvin_revision": CALVIN["revision"],
        "population": POPULATION,
        "chain_length": CHAIN_LENGTH,
        "replan_steps": None if definition.get("controller") == "feedback-v4" else 1,
        **{key: definition[key] for key in ("first", "last", "max_steps")},
    }
    if (
        value.get("controller", "relative") != definition.get("controller", "relative")
        or "replan_steps" not in value
    ):
        raise ValueError("CALVIN controller differs from the requested protocol")
    if any(
        type(value.get(key)) is not type(item) or value[key] != item
        for key, item in expected.items()
    ):
        raise ValueError("VidMan/CALVIN result protocol or sequence range differs")
    digest = value.get("sequence_manifest_sha256", "")
    if digest != MANIFEST_SHA256:
        raise ValueError(
            "CALVIN sequence population differs from the pinned 1000-chain manifest"
        )
    sources = value.get("source_sha256", {})
    if (
        not isinstance(sources, dict)
        or set(sources)
        != {"evaluator", "sequences", "initial_state", "tasks", "annotations", "scene"}
        or any(
            not isinstance(item, str) or not re.fullmatch(r"[a-f0-9]{64}", item)
            for item in sources.values()
        )
    ):
        raise ValueError("CALVIN source/configuration identities are missing")
    if sources != SOURCE_SHA256:
        raise ValueError(
            "CALVIN evaluator or scene/configuration differs from pinned bytes"
        )
    policy_fingerprint(value.get("policy"))
    rows = value.get("episode_records")
    if (
        not isinstance(rows, list)
        or len(rows) != definition["last"] - definition["first"]
    ):
        raise ValueError("CALVIN result does not cover the selected sequences")
    manifest = sequence_manifest()
    for index, row in zip(
        range(definition["first"], definition["last"]), rows, strict=True
    ):
        if not isinstance(row, dict):
            raise ValueError("CALVIN episode records must be objects")  # noqa: TRY004 -- invalid external JSON
        if type(row.get("sequence_index")) is not int or row["sequence_index"] != index:
            raise ValueError("CALVIN sequence order/identity differs")
        if row.get("episode_id") != f"calvin/{index:04d}":
            raise ValueError("CALVIN episode identity differs")
        chain = row.get("sequence")
        if (
            not isinstance(chain, list)
            or len(chain) != CHAIN_LENGTH
            or any(not isinstance(task, str) or not task for task in chain)
        ):
            raise ValueError("CALVIN requires five named tasks per sequence")
        if chain != manifest[index]["tasks"] or _canonical_json(
            row.get("initial_condition")
        ) != _canonical_json(manifest[index]["initial_condition"]):
            raise ValueError(
                "CALVIN task order or initial condition differs from the official sequence"
            )
        successes = integer(
            row.get("completed"), "completed", minimum=0, maximum=CHAIN_LENGTH
        )
        subtasks = row.get("subtasks")
        count = min(successes + 1, CHAIN_LENGTH)
        if not isinstance(subtasks, list) or len(subtasks) != count:
            raise ValueError("CALVIN must stop at the first failed subtask")
        for task_index, subtask in enumerate(subtasks):
            if not isinstance(subtask, dict):
                raise ValueError("CALVIN subtask records must be objects")  # noqa: TRY004 -- invalid external JSON
            if (
                subtask.get("task") != chain[task_index]
                or type(subtask.get("success")) is not bool
            ):
                raise ValueError("CALVIN subtask identity or success marker differs")
            if subtask["success"] != (task_index < successes):
                raise ValueError("CALVIN subtask outcomes are not a successful prefix")
            steps = integer(
                subtask.get("steps"), "steps", maximum=definition["max_steps"]
            )
            if not subtask["success"] and steps != definition["max_steps"]:
                raise ValueError("an unfinished CALVIN subtask is not a scored failure")
        if (
            row.get("steps") != sum(task["steps"] for task in subtasks)
            or type(row.get("steps")) is not int
        ):
            raise ValueError("CALVIN step accounting differs")
    return value


def aggregate(rows):
    if not rows or len({row["sequence_index"] for row in rows}) != len(rows):
        raise ValueError("CALVIN sequences must be nonempty and unique")
    counts = [
        integer(row["completed"], "completed", minimum=0, maximum=CHAIN_LENGTH)
        for row in rows
    ]
    return {
        **{
            f"success_rate_{level}": sum(count >= level for count in counts)
            / len(counts)
            for level in range(1, CHAIN_LENGTH + 1)
        },
        "average_length": sum(counts) / len(counts),
    }
