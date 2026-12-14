"""Generic helpers for turning a pinned dataset release into answer-separated manifests.

Each benchmark keeps its own release logic and ``resources.json`` in
``_backends/<name>/data.py``, exposing ``download(spec, dest)``,
``prepare(dest, resources)`` and optionally ``validate(dest)``, plus a standalone
``python -m worldaakit.benchmarks._backends.<name>.data`` CLI via :func:`run_data_cli`.
Only benchmark-independent helpers live here. Heavy readers (pyarrow, Pillow) are
imported where used.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path


# ---- files -------------------------------------------------------------------------------


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def write_lines(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def image_file(root, data):
    """Store encoded image bytes content-addressed under data/media/images; return relative path."""
    from PIL import Image

    digest = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(im.format, ".img")
        im.verify()
    path = root / "data/media/images" / (digest + ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing image hash differs: {path}")
    else:
        path.write_bytes(data)
    return str(path.relative_to(root))


# ---- acquisition -------------------------------------------------------------------------


def fetch(url, path):
    """Download url to path once. A dropped connection must not leave a truncated file that
    later runs would accept, so the byte count is checked against Content-Length."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
        expected = src.headers.get("Content-Length")
        shutil.copyfileobj(src, out)
    if expected is not None and tmp.stat().st_size != int(expected):
        size = tmp.stat().st_size
        tmp.unlink()
        raise OSError(f"Incomplete download of {url}: {size} of {expected} bytes; rerun to retry")
    tmp.replace(path)
    return path


def hf_snapshot(spec, raw, patterns):
    """Download the pinned Hugging Face dataset revision named in resources.json."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=spec["dataset"].removeprefix("https://huggingface.co/datasets/"),
        repo_type="dataset",
        revision=spec["dataset_revision"],
        local_dir=raw,
        allow_patterns=list(patterns) + ["README.md", "*LICENSE*"],
    )


def raw_dir(dest):
    raw = Path(dest) / "download"
    raw.mkdir(parents=True, exist_ok=True)
    return raw


def record_release(dest, spec):
    (Path(dest) / "release.json").write_text(json.dumps(spec, indent=2) + "\n")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size != src.stat().st_size:
            raise ValueError("Conflicting existing file: " + str(dst))
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def unpack(raw):
    out = raw / "extracted"
    out.mkdir(exist_ok=True)
    for archive in list(raw.rglob("*")):
        if out in archive.parents or not archive.is_file():
            continue
        if archive.suffix not in (".zip", ".tar", ".gz", ".tgz"):
            continue
        target = out / archive.name.replace(".", "_")
        if (target / ".complete").exists():
            continue
        target.mkdir(exist_ok=True)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    dest = (target / entry.filename).resolve()
                    if not dest.is_relative_to(target.resolve()):
                        raise ValueError("Unsafe archive path")
                    if entry.external_attr >> 16 & 0o170000 == 0o120000:
                        raise ValueError("Archive symlink rejected")
                z.extractall(target)
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive) as t:
                for item in t:
                    if (
                        not (target / item.name).resolve().is_relative_to(target.resolve())
                        or item.issym()
                        or item.islnk()
                    ):
                        raise ValueError("Unsafe archive member")
                t.extractall(target)
        else:
            continue
        (target / ".complete").touch()


class Release:
    """The unpacked files under <dest>/download, and helpers to copy them into data/."""

    def __init__(self, dest):
        self.dest = Path(dest)
        self.raw = self.dest / "download"
        unpack(self.raw)
        self.source = self.dest / "data/source"
        self.source.mkdir(parents=True, exist_ok=True)
        self.files = [p for p in self.raw.rglob("*") if p.is_file() and ".cache" not in p.parts]

    def find(self, filename):
        matches = [p for p in self.files if p.name.lower() == filename.lower()]
        if not matches:
            raise FileNotFoundError("Release lacks " + filename)
        return matches[0]

    def json(self, filename):
        return json.loads(self.find(filename).read_text())

    def write(self, filename, value):
        write_json(self.source / filename, value)

    def media(self, relative, basename):
        matches = [p for p in self.files if p.as_posix().endswith("/" + str(basename))]
        if not matches:
            raise FileNotFoundError(basename)
        link(matches[0], self.dest / relative)


# ---- manifests ---------------------------------------------------------------------------


def media(kind, path, position=0):
    return dict(type=kind, path=str(path), position=position)


class Manifest:
    """Collects questions and their separately stored answers for one split file."""

    def __init__(self, root):
        self.root = Path(root)
        self.questions = []
        self.answers = []

    def add(self, sample_id, question, options, inputs, metadata, answer):
        sample_id = str(sample_id)
        self.questions.append(
            dict(id=sample_id, question=question, options=options, media=inputs, metadata=metadata)
        )
        self.answers.append(dict(id=sample_id, answer=answer))

    def save(self, stem, count):
        b, questions, answers = self.root, self.questions, self.answers
        ids = [q["id"] for q in questions]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"{b.name}: question IDs/count mismatch")
        if ids != [a["id"] for a in answers]:
            raise ValueError("Answer ID order mismatch")
        if any("answer" in q or "ground_truth" in q or "polygon" in q for q in questions):
            raise ValueError("Ground truth leaked into inference manifest")
        write_lines(b / f"data/manifests/{stem}.questions.jsonl", questions)
        write_lines(b / f"data/manifests/{stem}.answers.jsonl", answers)
        return dict(
            questions=f"data/manifests/{stem}.questions.jsonl",
            answers=f"data/manifests/{stem}.answers.jsonl",
            count=count,
        )


def write_config(root, name, splits, *, default_split, output_protocol):
    """Write configs/benchmark.json, which ManifestBenchmark reads to locate split manifests."""
    root = Path(root)
    path = root / "configs/benchmark.json"
    config = read_json(path) if path.exists() else {"name": name}
    config.update(
        splits=splits,
        default_split=default_split,
        status="prepared",
        ready=False,
        video_frames=32,
        judge_required=False,
        output_protocol=output_protocol,
    )
    write_json(path, config)
    print(name, {k: v["count"] for k, v in splits.items()}, flush=True)


def validate_manifests(dest):
    """Check split membership, answer isolation and that every referenced media file exists."""
    dest = Path(dest)
    cfg = read_json(dest / "configs/benchmark.json")
    for split, s in cfg["splits"].items():
        all_qs = jsonl(dest / s["questions"])
        qs = [
            q
            for q in all_qs
            if all(q["metadata"].get(k) == v for k, v in s.get("filter", {}).items())
        ]
        ans = jsonl(dest / s["answers"])
        if len(qs) != s["count"] or len({q["id"] for q in qs}) != len(qs):
            raise ValueError("Question membership mismatch")
        if len({x["id"] for x in ans}) != len(ans) or {q["id"] for q in all_qs} != {
            x["id"] for x in ans
        }:
            raise ValueError("Answer membership mismatch")
        for q in qs:
            if any(k in q for k in ("answer", "ground_truth", "polygon")):
                raise ValueError("GT leaked into question manifest")
            for m in q["media"]:
                path = dest / m["path"]
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
        print(split, len(qs), "validated")


def run_data_cli(benchmark_id, module, resources_dir, argv=None):
    """Per-benchmark CLI entry point for ``download | prepare | validate``."""
    parser = argparse.ArgumentParser(
        description=f"Download, prepare, or validate pinned data for {benchmark_id}."
    )
    parser.add_argument("action", choices=("download", "prepare", "validate"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("WORLDAAKIT_DATA", Path.cwd() / "worldaakit_data")),
        help="Root directory containing per-benchmark data folders (default: $WORLDAAKIT_DATA or ./worldaakit_data).",
    )
    args = parser.parse_args(argv)
    resources = Path(resources_dir)
    dest = args.data_root / benchmark_id
    if args.action == "download":
        module.download(read_json(resources / "resources.json"), dest)
    elif args.action == "prepare":
        module.prepare(dest, resources)
    else:
        getattr(module, "validate", validate_manifests)(dest)
