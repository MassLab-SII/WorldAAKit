"""Pinned PhysBench release + curation policy -> answer-separated manifests."""

import json

from ..._shared.data_release import (
    Manifest, Release, fetch, hf_snapshot, media, raw_dir, read_json, record_release,
    write_config, write_json,
)


def download(spec, dest):
    raw = raw_dir(dest)
    hf_snapshot(spec, raw, ["test.json", "image.zip", "video.zip"])
    base = (
        "https://raw.githubusercontent.com/physical-superintelligence-lab/PhysBench/"
        + spec["code_commit"]
        + "/eval/physbench/"
    )
    fetch(base + "test_answer.json", raw / "official_answers.json")
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    policy = json.loads((resources / "curation_policy.json").read_text())
    excluded = set(policy["excluded_ids"])
    release.write("answers.json", release.json("official_answers.json"))
    questions = []
    for original in release.json("test.json"):
        if original["idx"] in excluded:
            continue
        row = dict(original)
        if row.get("split") not in ("val", "test"):
            raise ValueError("PhysBench release must declare val/test membership")
        row.pop("answer", None)
        if isinstance(row["file_name"], str):
            row["file_name"] = [row["file_name"]]
        questions.append(row)
        for filename in row["file_name"]:
            kind = "videos/" if filename.lower().endswith(".mp4") else "images/"
            release.media("data/media/" + kind + filename, filename)
    release.write("questions.json", questions)
    write_json(dest / "configs/curation_policy.json", policy)

    source = release.source
    manifest = Manifest(dest)
    truth = {r["idx"]: r for r in read_json(source / "answers.json")}
    bad = set(read_json(dest / "configs/curation_policy.json")["excluded_ids"])
    for row in read_json(source / "questions.json"):
        if row["idx"] in bad:
            raise ValueError("Excluded PhysBench ID reintroduced")
        gt = truth[row["idx"]]
        if gt["answer"] not in {"A", "B", "C", "D"}:
            raise ValueError("Invalid official label")
        meta = {k: gt[k] for k in ["task_type", "sub_type", "ability_type", "mode"]}
        meta["split"] = row["split"]
        inputs = [
            media(
                "video" if f.lower().endswith(".mp4") else "image",
                f"data/media/{'videos' if f.lower().endswith('.mp4') else 'images'}/{f}",
                i,
            )
            for i, f in enumerate(row["file_name"])
        ]
        manifest.add(row["idx"], row["question"], None, inputs, meta, gt["answer"])
    full = manifest.save("full", 9978)
    splits = {
        "full": full,
        "val": dict(full, count=199, filter={"split": "val"}),
        "test": dict(full, count=9779, filter={"split": "test"}),
    }
    write_config(dest, "physbench", splits, default_split="full", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("physbench", sys.modules[__name__], _Path(__file__).resolve().parent)
