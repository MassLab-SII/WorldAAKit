"""Pinned VSI-Bench release -> answer-separated manifests with the pruned (debiased) flag."""

import json

from ..._shared.data_release import (
    Manifest, Release, hf_snapshot, jsonl, media, raw_dir, record_release, write_config, write_lines,
)


def download(spec, dest):
    hf_snapshot(spec, raw_dir(dest), ["test.jsonl", "*.zip", "pruned_ids.txt"])
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    source = release.source
    records = jsonl(release.find("test.jsonl"))
    pruned = set(json.loads((resources / "pruned_ids.json").read_text()))
    write_lines(source / "test.jsonl", records)
    write_lines(
        source / "answers_original.jsonl",
        [
            {
                "id": x["id"],
                "ground_truth": x["ground_truth"],
                "pruned": x["id"] in pruned,
                "question_type": x["question_type"],
            }
            for x in records
        ],
    )
    for row in records:
        release.media(
            "data/media/videos/" + row["dataset"] + "/" + row["scene_name"] + ".mp4",
            row["scene_name"] + ".mp4",
        )

    manifest = Manifest(dest)
    labels = {r["id"]: r for r in jsonl(source / "answers_original.jsonl")}
    for row in jsonl(source / "test.jsonl"):
        gt = labels[row["id"]]
        assert row["ground_truth"] == gt["ground_truth"]
        meta = {k: row[k] for k in ["dataset", "scene_name", "question_type"]}
        meta["pruned"] = bool(gt["pruned"])
        manifest.add(
            row["id"],
            row["question"],
            row.get("options"),
            [media("video", f"data/media/videos/{row['dataset']}/{row['scene_name']}.mp4")],
            meta,
            row["ground_truth"],
        )
    full = manifest.save("full", 5130)
    splits = {
        "full": full,
        "debiased": dict(full, count=2362, filter={"pruned": False}),
        "pruned": dict(full, count=2768, filter={"pruned": True}),
    }
    write_config(dest, "vsi-bench", splits, default_split="full", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("vsi-bench", sys.modules[__name__], _Path(__file__).resolve().parent)
