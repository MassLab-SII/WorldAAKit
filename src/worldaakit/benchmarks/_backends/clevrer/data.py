"""Pinned CLEVRER train/validation release -> answer-separated manifests."""

import hashlib

from ..._shared.data_release import Manifest, Release, fetch, media, raw_dir, read_json, record_release, write_config

COUNTS = (("train", 152572), ("validation", 76368))


def download(spec, dest):
    raw = raw_dir(dest)
    for split, url in spec["question_urls"].items():
        path = fetch(url, raw / (split + ".json"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["question_sha256"][split]:
            raise ValueError("CLEVRER question release digest changed")
    for split, url in spec["video_urls"].items():
        fetch(url, raw / ("video_" + split + ".zip"))
    record_release(dest, spec)


def prepare(dest, resources):
    release = Release(dest)
    for split, _ in COUNTS:
        data = release.json(split + ".json")
        release.write(split + ".json", data)
        for scene in data:
            filename = "video_" + str(scene["scene_index"]).zfill(5) + ".mp4"
            release.media("data/media/videos/" + split + "/" + filename, filename)

    if (release.source / "test.json").exists():
        raise ValueError("Unanswered CLEVRER test split must remain excluded")
    splits = {}
    for split, count in COUNTS:
        manifest = Manifest(dest)
        for scene in read_json(release.source / f"{split}.json"):
            scene_id = scene["scene_index"]
            for row in scene["questions"]:
                options = [
                    {"choice_id": c["choice_id"], "choice": c["choice"]}
                    for c in row.get("choices", [])
                ] or None
                gt = (
                    {str(c["choice_id"]): c["answer"] for c in row.get("choices", [])}
                    if options
                    else row["answer"]
                )
                manifest.add(
                    f"{scene_id}:{row['question_id']}",
                    row["question"],
                    options,
                    [media("video", f"data/media/videos/{split}/video_{scene_id:05d}.mp4")],
                    dict(
                        split=split,
                        scene_index=scene_id,
                        question_id=row["question_id"],
                        question_type=row["question_type"],
                    ),
                    gt,
                )
        splits[split] = manifest.save(split, count)
    write_config(
        dest, "clevrer", splits, default_split="validation", output_protocol="choice_map_or_short_answer"
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("clevrer", sys.modules[__name__], _Path(__file__).resolve().parent)
