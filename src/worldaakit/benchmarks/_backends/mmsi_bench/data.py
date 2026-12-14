"""Pinned MMSI-Bench parquet -> ordered images and answer-separated manifests."""

from ..._shared.data_release import (
    Manifest, Release, hf_snapshot, image_file, jsonl, link, media, raw_dir, record_release,
    write_config, write_lines,
)


def download(spec, dest):
    hf_snapshot(spec, raw_dir(dest), ["MMSI_Bench.parquet"])
    record_release(dest, spec)


def prepare(dest, resources):
    import pyarrow.parquet as pq

    release = Release(dest)
    source = release.source
    p = release.find("MMSI_Bench.parquet")
    link(p, source / p.name)
    questions, answers = [], []
    for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            ims = []
            for i, data in enumerate(row["images"]):
                filename = image_file(dest, data)
                ims.append({"path": filename.removeprefix("data/media/"), "position": i})
            questions.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "question_type": row["question_type"],
                    "image_count": len(ims),
                    "ordered_images": ims,
                }
            )
            answers.append({"id": row["id"], "answer": row["answer"]})
    write_lines(source / "inference_original.jsonl", questions)
    write_lines(source / "answers_original.jsonl", answers)

    manifest = Manifest(dest)
    truth = {str(x["id"]): x["answer"] for x in jsonl(source / "answers_original.jsonl")}
    annotations = {
        str(x["id"]): x
        for x in pq.read_table(
            source / "MMSI_Bench.parquet", columns=["id", "question_type", "difficulty", "answer"]
        ).to_pylist()
    }
    for row in jsonl(source / "inference_original.jsonl"):
        meta = dict(
            question_type=row["question_type"],
            difficulty=annotations[str(row["id"])]["difficulty"],
            image_count=row["image_count"],
        )
        inputs = [
            media("image", "data/media/" + im["path"], im["position"])
            for im in row["ordered_images"]
        ]
        assert truth[str(row["id"])] == annotations[str(row["id"])]["answer"]
        manifest.add(row["id"], row["question"], None, inputs, meta, truth[str(row["id"])])
    splits = {"test": manifest.save("test", 1000)}
    write_config(dest, "mmsi-bench", splits, default_split="test", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("mmsi-bench", sys.modules[__name__], _Path(__file__).resolve().parent)
