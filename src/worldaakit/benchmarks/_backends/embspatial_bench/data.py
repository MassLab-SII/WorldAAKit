"""Pinned EmbSpatial-Bench release -> answer-separated manifests."""

import base64

from ..._shared.data_release import (
    Manifest, Release, hf_snapshot, image_file, link, media, raw_dir, read_json,
    record_release, write_config,
)


def download(spec, dest):
    hf_snapshot(spec, raw_dir(dest), ["embspatial_bench.json"])
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    link(release.find("embspatial_bench.json"), release.source / "embspatial_bench.json")
    manifest = Manifest(dest)
    for row in read_json(release.source / "embspatial_bench.json"):
        path = image_file(dest, base64.b64decode(row["image"]))
        answer = chr(65 + row["answer"])
        if not 0 <= row["answer"] < len(row["answer_options"]):
            raise ValueError("Answer index out of range")
        manifest.add(
            row["question_id"],
            row["question"],
            row["answer_options"],
            [media("image", path)],
            {k: row[k] for k in ["relation", "data_source", "scene_id"]},
            answer,
        )
    splits = {"test": manifest.save("test", 3640)}
    write_config(dest, "embspatial-bench", splits, default_split="test", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("embspatial-bench", sys.modules[__name__], _Path(__file__).resolve().parent)
