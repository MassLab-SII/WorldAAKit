"""Pinned PIO S1/S2 release (author repository) -> answer-separated manifests."""

import json

from ..._shared.data_release import Manifest, Release, fetch, media, raw_dir, read_json, record_release, write_config


def download(spec, dest):
    raw = raw_dir(dest)
    base = "https://raw.githubusercontent.com/xavihart/PIO/" + spec["code_commit"] + "/data/"
    p = fetch(base + "s1s2.json", raw / "s1s2.json")
    for item in json.loads(p.read_text()):
        fetch(base + "images_s1s2/" + item["image_path"], raw / "images" / item["image_path"])
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    data = release.json("s1s2.json")
    release.write("s1s2.json", data)
    for row in data:
        release.media("data/media/images/" + row["image_path"], row["image_path"])

    manifest = Manifest(dest)
    for i, row in enumerate(read_json(release.source / "s1s2.json")):
        gt = {k: row[k] for k in ["polygon", "width", "height"]}
        manifest.add(
            f"s1s2_{i:04d}",
            row["lang"],
            None,
            [media("image", f"data/media/images/{row['image_path']}")],
            {k: row[k] for k in ["s1_or_s2", "subclasses", "dataset_name", "width", "height"]},
            gt,
        )
    full = manifest.save("all", 500)
    splits = {
        "all": full,
        "s1": dict(full, count=229, filter={"s1_or_s2": "s1"}),
        "s2": dict(full, count=271, filter={"s1_or_s2": "s2"}),
    }
    write_config(dest, "pio", splits, default_split="all", output_protocol="normalized_bbox")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("pio", sys.modules[__name__], _Path(__file__).resolve().parent)
