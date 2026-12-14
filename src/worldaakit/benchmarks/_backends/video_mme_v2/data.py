"""Pinned Video-MME-v2 release -> answer-separated manifests (run via python -m)."""

from ..._shared.data_release import (
    Manifest, Release, hf_snapshot, link, media, raw_dir, record_release, write_config,
)


def download(spec, dest):
    hf_snapshot(spec, raw_dir(dest), ["test.parquet", "subtitle.zip", "videos/*.zip"])
    record_release(dest, spec)


def prepare(dest, resources):
    import pyarrow.parquet as pq

    release = Release(dest)
    p = release.find("test.parquet")
    link(p, release.source / p.name)
    for row in pq.read_table(p, columns=["video_id"]).to_pylist():
        video = str(row["video_id"])
        release.media("data/media/videos/" + video + ".mp4", video + ".mp4")
        matches = [x for x in release.files if x.name == video + ".jsonl"]
        if matches:
            link(matches[0], dest / "data/media/subtitles" / matches[0].name)

    manifest = Manifest(dest)
    for row in pq.read_table(release.source / "test.parquet").to_pylist():
        meta = {
            k: row[k]
            for k in ["video_id", "group_type", "group_structure", "level", "second_head", "third_head"]
        }
        meta["subtitle_path"] = f"data/media/subtitles/{row['video_id']}.jsonl"
        manifest.add(
            row["question_id"],
            row["question"],
            row["options"],
            [media("video", f"data/media/videos/{row['video_id']}.mp4")],
            meta,
            row["answer"],
        )
    splits = {"test": manifest.save("test", 3200)}
    write_config(dest, "video-mme-v2", splits, default_split="test", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("video-mme-v2", sys.modules[__name__], _Path(__file__).resolve().parent)
