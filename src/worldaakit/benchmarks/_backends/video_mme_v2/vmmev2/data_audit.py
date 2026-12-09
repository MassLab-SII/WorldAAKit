"""Dataset contract checks and deterministic engineering selections."""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    CANARY_SELECTION,
    DATASET_REVISION,
    FULL_SELECTION,
    PILOT_SELECTION,
)
from .utils import atomic_write_json, canonical_json, ordered_unique, sha256_file


EXPECTED_ROWS = 3200
EXPECTED_VIDEOS = 800
EXPECTED_GROUP_COUNTS = {"relevance": 519, "logic": 281}
EXPECTED_LEVEL_COUNTS = {"1": 1053, "2": 1049, "3": 1098}
EXPECTED_STRUCTURES = {
    "4",
    "[1,2,3,4]",
    "[1,[2,3],4]",
    "[[1,2],3,4]",
}


def normalize_structure(value: Any) -> str:
    text = str(value).replace(" ", "")
    if text == "4":
        return text
    parsed = ast.literal_eval(text)
    return json.dumps(parsed, separators=(",", ":"))


def option_letters(options: Any) -> list[str]:
    return re.findall(r"(?m)^\s*([A-H])\s*[\.\):]\s*", str(options))


def question_number(question_id: str) -> int:
    match = re.search(r"-(\d+)$", str(question_id))
    if not match:
        raise ValueError(f"question_id has no numeric suffix: {question_id!r}")
    return int(match.group(1))


def validate_dataframe(data: pd.DataFrame) -> dict[str, Any]:
    required = {
        "video_id",
        "group_type",
        "group_structure",
        "question_id",
        "question",
        "options",
        "answer",
        "level",
        "second_head",
        "third_head",
    }
    missing_columns = sorted(required - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    errors: list[str] = []
    if len(data) != EXPECTED_ROWS:
        errors.append(f"expected {EXPECTED_ROWS} rows, found {len(data)}")
    if data["question_id"].nunique() != EXPECTED_ROWS:
        errors.append("question_id values are not exactly 3,200 unique values")
    if data["video_id"].nunique() != EXPECTED_VIDEOS:
        errors.append("video_id values are not exactly 800 unique values")

    group_sizes = data.groupby("video_id", sort=False).size()
    bad_sizes = group_sizes[group_sizes != 4]
    if not bad_sizes.empty:
        errors.append(f"{len(bad_sizes)} video groups do not contain exactly four questions")

    bad_groups: list[str] = []
    bad_question_numbers: list[str] = []
    for video_id, group in data.groupby("video_id", sort=False):
        for column in ("group_type", "group_structure"):
            if group[column].astype(str).nunique() != 1:
                bad_groups.append(f"{video_id}:{column}")
        if sorted(question_number(value) for value in group["question_id"]) != [1, 2, 3, 4]:
            bad_question_numbers.append(str(video_id))
    if bad_groups:
        errors.append(f"inconsistent group metadata: {bad_groups[:10]}")
    if bad_question_numbers:
        errors.append(f"invalid Q1-Q4 identifiers: {bad_question_numbers[:10]}")

    row_group_counts = data["group_type"].value_counts().to_dict()
    group_counts = {key: int(value // 4) for key, value in row_group_counts.items()}
    if group_counts != EXPECTED_GROUP_COUNTS:
        errors.append(f"group counts differ: {group_counts}")

    level_counts = data["level"].astype(str).value_counts().sort_index().to_dict()
    if level_counts != EXPECTED_LEVEL_COUNTS:
        errors.append(f"level counts differ: {level_counts}")

    structures = data["group_structure"].map(normalize_structure)
    structure_values = set(structures)
    if structure_values != EXPECTED_STRUCTURES:
        errors.append(f"group structures differ: {sorted(structure_values)}")

    second_heads = sorted(data["second_head"].dropna().astype(str).unique())
    third_heads = sorted(data["third_head"].dropna().astype(str).unique())
    if len(second_heads) != 10:
        errors.append(f"expected 10 second-head labels, found {len(second_heads)}")
    if len(third_heads) != 33:
        errors.append(f"expected 33 third-head labels, found {len(third_heads)}")

    option_distribution: collections.Counter[int] = collections.Counter()
    invalid_answers: list[str] = []
    malformed_options: list[str] = []
    for row in data.itertuples(index=False):
        letters = option_letters(row.options)
        option_distribution[len(letters)] += 1
        if not letters or len(letters) != len(set(letters)):
            malformed_options.append(str(row.question_id))
        if str(row.answer).strip() not in letters:
            invalid_answers.append(str(row.question_id))
    if malformed_options:
        errors.append(f"malformed option lists: {malformed_options[:10]}")
    if invalid_answers:
        errors.append(f"answers outside actual options: {invalid_answers[:10]}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "rows": int(len(data)),
        "unique_question_ids": int(data["question_id"].nunique()),
        "unique_video_ids": int(data["video_id"].nunique()),
        "group_counts": group_counts,
        "group_structure_row_counts": {
            key: int(value) for key, value in structures.value_counts().to_dict().items()
        },
        "level_row_counts": {key: int(value) for key, value in level_counts.items()},
        "second_head_count": len(second_heads),
        "third_head_count": len(third_heads),
        "second_heads": second_heads,
        "third_heads": third_heads,
        "option_count_distribution": {
            str(key): int(value) for key, value in sorted(option_distribution.items())
        },
    }
    if errors:
        raise ValueError("; ".join(errors))
    return report


def group_features(group: pd.DataFrame) -> set[str]:
    return {
        f"group_type:{str(group.iloc[0]['group_type'])}",
        f"group_structure:{normalize_structure(group.iloc[0]['group_structure'])}",
        *(f"level:{value}" for value in group["level"].astype(str).unique()),
        *(f"second:{value}" for value in group["second_head"].astype(str).unique()),
        *(f"third:{value}" for value in group["third_head"].astype(str).unique()),
    }


def choose_canary(data: pd.DataFrame, count: int = 16) -> list[str]:
    groups = [(str(video_id), group.copy()) for video_id, group in data.groupby("video_id", sort=False)]
    required = {
        "group_type:relevance",
        "group_type:logic",
        *(f"group_structure:{value}" for value in EXPECTED_STRUCTURES),
        "level:1",
        "level:2",
        "level:3",
    }
    covered: set[str] = set()
    chosen: list[str] = []
    remaining = groups.copy()
    while len(chosen) < count:
        scored: list[tuple[int, int, int, str, pd.DataFrame]] = []
        for video_id, group in remaining:
            features = group_features(group)
            required_gain = len((features & required) - covered)
            second_gain = len({item for item in features - covered if item.startswith("second:")})
            third_gain = len({item for item in features - covered if item.startswith("third:")})
            scored.append((required_gain, second_gain, third_gain, video_id, group))
        if not scored:
            raise ValueError("not enough video groups to construct canary")
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        _, _, _, video_id, group = scored[0]
        chosen.append(video_id)
        covered.update(group_features(group))
        remaining = [(vid, grp) for vid, grp in remaining if vid != video_id]
    if not required <= covered:
        raise ValueError(f"canary does not cover required features: {sorted(required - covered)}")
    original_order = ordered_unique(data["video_id"].astype(str))
    chosen_set = set(chosen)
    return [video_id for video_id in original_order if video_id in chosen_set]


def choose_pilot(data: pd.DataFrame, count: int = 80) -> list[str]:
    video_ids = ordered_unique(data["video_id"].astype(str))
    ranked = sorted(
        video_ids,
        key=lambda video_id: hashlib.sha256(
            f"{DATASET_REVISION}:{video_id}".encode("utf-8")
        ).hexdigest(),
    )
    chosen = set(ranked[:count])
    return [video_id for video_id in video_ids if video_id in chosen]


def distribution_for(data: pd.DataFrame) -> dict[str, Any]:
    group_rows = data.groupby("video_id", sort=False).first()
    return {
        "group_type_groups": {
            str(key): int(value)
            for key, value in group_rows["group_type"].value_counts().to_dict().items()
        },
        "group_structure_groups": {
            normalize_structure(key): int(value)
            for key, value in group_rows["group_structure"].value_counts().to_dict().items()
        },
        "level_rows": {
            str(key): int(value)
            for key, value in data["level"].astype(str).value_counts().sort_index().to_dict().items()
        },
        "second_head_rows": {
            str(key): int(value)
            for key, value in data["second_head"].value_counts().sort_index().to_dict().items()
        },
        "third_head_rows": {
            str(key): int(value)
            for key, value in data["third_head"].value_counts().sort_index().to_dict().items()
        },
    }


def build_manifest(
    data: pd.DataFrame,
    selection_id: str,
    video_ids: list[str],
    rule: str,
    eligible_for_paper_comparison: bool,
) -> dict[str, Any]:
    selected = data[data["video_id"].astype(str).isin(set(video_ids))].copy()
    ordered_videos = ordered_unique(selected["video_id"].astype(str))
    question_ids = selected["question_id"].astype(str).tolist()
    hash_payload = {
        "dataset_revision": DATASET_REVISION,
        "selection_id": selection_id,
        "question_ids": question_ids,
        "video_ids": ordered_videos,
    }
    return {
        **hash_payload,
        "selection_rule": rule,
        "selection_sha256": hashlib.sha256(
            canonical_json(hash_payload).encode("utf-8")
        ).hexdigest(),
        "question_count": len(question_ids),
        "video_count": len(ordered_videos),
        "eligible_for_paper_comparison": eligible_for_paper_comparison,
        "distribution": distribution_for(selected),
    }


def media_inventory(
    expected_video_ids: list[str],
    subtitle_dir: Path | None,
    video_dir: Path | None,
) -> dict[str, Any]:
    expected = set(expected_video_ids)
    subtitle_ids = (
        {path.stem for path in subtitle_dir.glob("*.jsonl")} if subtitle_dir and subtitle_dir.exists() else set()
    )
    video_ids = (
        {path.stem for path in video_dir.glob("*.mp4")} if video_dir and video_dir.exists() else set()
    )
    return {
        "expected_count": len(expected),
        "subtitle_count": len(subtitle_ids),
        "video_count": len(video_ids),
        "missing_subtitle_ids": sorted(expected - subtitle_ids),
        "extra_subtitle_ids": sorted(subtitle_ids - expected),
        "missing_video_ids": sorted(expected - video_ids),
        "extra_video_ids": sorted(video_ids - expected),
    }


def run_audit(
    parquet_path: Path,
    manifest_dir: Path,
    derived_dir: Path,
    report_path: Path,
    subtitle_dir: Path | None = None,
    video_dir: Path | None = None,
    strict_media: bool = False,
) -> dict[str, Any]:
    data = pd.read_parquet(parquet_path).copy()
    for column in ("video_id", "question_id", "answer", "level"):
        data[column] = data[column].astype(str)
    contract = validate_dataframe(data)

    full_videos = ordered_unique(data["video_id"])
    canary_videos = choose_canary(data)
    pilot_videos = choose_pilot(data)
    manifests = {
        FULL_SELECTION: build_manifest(
            data,
            FULL_SELECTION,
            full_videos,
            "all rows from the fixed test.parquet revision in original order",
            True,
        ),
        CANARY_SELECTION: build_manifest(
            data,
            CANARY_SELECTION,
            canary_videos,
            "deterministic greedy coverage of group types, structures, levels, and task heads",
            False,
        ),
        PILOT_SELECTION: build_manifest(
            data,
            PILOT_SELECTION,
            pilot_videos,
            "lowest 80 sha256(dataset_revision:video_id), restored to dataset order",
            False,
        ),
    }
    for selection_id, manifest in manifests.items():
        atomic_write_json(manifest_dir / f"{selection_id}.json", manifest)

    derived_dir.mkdir(parents=True, exist_ok=True)
    inference = data.drop(columns=["answer"]).copy()
    inference.to_parquet(derived_dir / "inference_full3200.parquet", index=False)
    atomic_write_json(
        derived_dir / "answers.full3200.json",
        {
            "dataset_revision": DATASET_REVISION,
            "answers": dict(zip(data["question_id"], data["answer"])),
        },
    )

    inventory = media_inventory(full_videos, subtitle_dir, video_dir)
    media_complete = not any(
        inventory[key]
        for key in (
            "missing_subtitle_ids",
            "extra_subtitle_ids",
            "missing_video_ids",
            "extra_video_ids",
        )
    )
    if strict_media and not media_complete:
        raise ValueError("strict media audit failed; see media_inventory in report")

    report = {
        "run_id": "VMMEV2-DATA-AUDIT",
        "status": "PASS" if (contract["status"] == "PASS" and (media_complete or not strict_media)) else "FAIL",
        "dataset_revision": DATASET_REVISION,
        "parquet_path": str(parquet_path.resolve()),
        "parquet_sha256": sha256_file(parquet_path),
        "contract": contract,
        "selections": {
            key: {
                "question_count": value["question_count"],
                "video_count": value["video_count"],
                "selection_sha256": value["selection_sha256"],
            }
            for key, value in manifests.items()
        },
        "media_complete": media_complete,
        "media_inventory": inventory,
    }
    atomic_write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--derived-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--subtitle-dir", type=Path)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--strict-media", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_audit(
        parquet_path=args.parquet,
        manifest_dir=args.manifest_dir,
        derived_dir=args.derived_dir,
        report_path=args.report,
        subtitle_dir=args.subtitle_dir,
        video_dir=args.video_dir,
        strict_media=args.strict_media,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

