"""Read the two released CV-Bench tables, rendering only selected images."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..._shared.data_release import Manifest, Release, hf_snapshot, link, raw_dir, record_release, write_config

SPLIT_COUNTS = {"2D": 1438, "3D": 1200}
METADATA_COLUMNS = ("type", "task", "source", "source_dataset", "filename", "source_filename")


def release_files(root, split="test"):
    if split != "test" and split not in SPLIT_COUNTS:
        raise ValueError(f"CV-Bench split must be test, 2D, or 3D; got {split!r}")
    dimensions = SPLIT_COUNTS if split == "test" else (split,)
    filenames = {dim: f"test_{dim.lower()}.parquet" for dim in dimensions}
    directory = root
    if (
        not any((root / name).is_file() for name in filenames.values())
        and (root / "download").is_dir()
    ):
        directory = root / "download"
    return {dim: directory / name for dim, name in filenames.items()}


def read_questions(files):
    import pyarrow.parquet as pq

    questions, answers = [], {}
    columns = ["idx", "question", "choices", "answer", *METADATA_COLUMNS]
    for dim, path in files.items():
        table = pq.ParquetFile(path)
        if table.metadata.num_rows != SPLIT_COUNTS[dim]:
            raise ValueError(
                f"CV-Bench {dim} expects {SPLIT_COUNTS[dim]} rows, found {table.metadata.num_rows}"
            )
        for batch in table.iter_batches(columns=columns, batch_size=256):
            for row in batch.to_pylist():
                case_id = str(row["idx"])
                if case_id in answers or row["type"] != dim:
                    raise ValueError(f"Invalid CV-Bench {dim} membership for row {case_id}")
                questions.append(
                    {
                        "id": case_id,
                        "question": row["question"],
                        "options": row["choices"],
                        "metadata": {name: row[name] for name in METADATA_COLUMNS},
                    }
                )
                answers[case_id] = {"id": case_id, "answer": row["answer"].strip("() ")}
    return questions, answers


def _store_image(destination, data):
    from PIL import Image

    digest = hashlib.sha256(data).hexdigest()
    with Image.open(BytesIO(data)) as image:
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format, ".img")
        image.verify()
    path = destination / (digest + suffix)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    destination.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def attach_images(questions, files, root):
    """Materialize selected images in root, preserving the caller's question order."""
    import pyarrow.parquet as pq

    pending = {q["id"]: q for q in questions}
    destination = root / "data/media/images"
    for path in files.values():
        if not pending:
            break
        table = pq.ParquetFile(path)
        for group in range(table.num_row_groups):
            group_ids = table.read_row_group(group, columns=["idx"]).column("idx").to_pylist()
            if pending.keys().isdisjoint(map(str, group_ids)):
                continue
            for batch in table.iter_batches(
                row_groups=[group], columns=["idx", "image"], batch_size=16
            ):
                for row in batch.to_pylist():
                    question = pending.pop(str(row["idx"]), None)
                    if question is not None:
                        image = _store_image(destination, row["image"]["bytes"])
                        question["media"] = [
                            {"type": "image", "path": str(image.relative_to(root)), "position": 0}
                        ]
                if not pending:
                    return
    if pending:
        raise ValueError(f"CV-Bench images missing for {len(pending)} selected questions")


def download(spec, dest):
    """Fetch the pinned release tables; the adapter can read them directly from download/."""
    hf_snapshot(spec, raw_dir(dest), [f"test_{dim.lower()}.parquet" for dim in SPLIT_COUNTS])
    record_release(dest, spec)


def prepare(dest, resources):
    """Optionally export the full release into the manifest layout (configs/benchmark.json)."""
    release = Release(dest)
    for dim in SPLIT_COUNTS:
        name = f"test_{dim.lower()}.parquet"
        link(release.find(name), release.source / name)
    files = release_files(release.source)
    questions, answers = read_questions(files)
    attach_images(questions, files, dest)
    manifest = Manifest(dest)
    manifest.questions, manifest.answers = questions, [answers[q["id"]] for q in questions]
    full = manifest.save("test", sum(SPLIT_COUNTS.values()))
    splits = {"test": full, **{
        dim: dict(full, count=count, filter={"type": dim}) for dim, count in SPLIT_COUNTS.items()
    }}
    write_config(dest, "cv-bench", splits, default_split="test", output_protocol="short_answer")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    from ..._shared.data_release import run_data_cli

    run_data_cli("cv-bench", sys.modules[__name__], _Path(__file__).resolve().parent)
