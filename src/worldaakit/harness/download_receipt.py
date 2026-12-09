"""Write the download receipt that identifies downloaded weights.

    python -m worldaakit.harness.download_receipt DIR --repo ORG/NAME --revision SHA
    python -m worldaakit.harness.download_receipt DIR --repo NAME --revision REV --provider modelscope
    python -m worldaakit.harness.download_receipt --file FILE --out RECEIPT --repo ORG/NAME --revision SHA

The first two forms write ``DIR/.massworld-download-complete.json``. Resumable episodes
(``episode_cache_dir``), Cosmos Policy and the Qwen feedback controller identify a checkpoint by
it (``harness.recovery.checkpoint_identity``) and refuse it once a listed file has changed.

For a ``hf download --local-dir`` directory (the default provider, ``huggingface``), the receipt
lists the files Hugging Face recorded in ``DIR/.cache/huggingface/download``: each must come from
``--revision`` and match the hash the Hub published for it (SHA-256 for LFS files, the Git blob
SHA-1 otherwise). The fingerprint then depends only on the repository, revision and downloaded
files, so every complete download of a revision has the same one. Another provider (ModelScope,
a GCS bucket) leaves no such record: every file below DIR is listed with its SHA-256 as it is.

``--file`` writes the single-file receipt of Cosmos Policy's ``vae_receipt`` option: the resolved
file, its SHA-256, size and modification time, checked against the Hugging Face record when the
file was downloaded with ``--local-dir``.
"""
import argparse
import hashlib
import json
from pathlib import Path

from worldaakit.io import write_json

RECEIPT = ".massworld-download-complete.json"
HF_RECORDS = Path(".cache/huggingface/download")


def file_hashes(path):
    """``(sha256, git blob sha1, stat)`` of a file that did not change while it was read."""
    before = path.stat()
    sha256, blob = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % before.st_size)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            sha256.update(block)
            blob.update(block)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError(f"{path} changed while it was hashed")
    return sha256.hexdigest(), blob.hexdigest(), after


def hub_record(root, relative):
    """The ``(commit, etag)`` Hugging Face recorded for ``relative`` below ``root``, or ``None``."""
    path = root / HF_RECORDS / (str(relative) + ".metadata")
    if not path.is_file():
        return None
    lines = path.read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"incomplete Hugging Face download record: {path}")
    return lines[0].strip(), lines[1].strip().strip('"')


def check_revision(commit, revision, relative):
    if not (commit == revision or (len(revision) >= 7 and commit.startswith(revision))):
        raise ValueError(f"{relative} was downloaded from revision {commit}, not {revision}")


def verify(path, relative, record, revision):
    """One listed file: its hashes, and the Hub's, which it must match."""
    sha256, blob, stat = file_hashes(path)
    if record is None:
        algorithm, expected = "sha256", sha256
    else:
        commit, etag = record
        check_revision(commit, revision, relative)
        algorithm = "sha256" if len(etag) == 64 else "git-sha1"
        expected = etag
        if (sha256 if algorithm == "sha256" else blob) != etag:
            raise ValueError(f"{relative} differs from the file the Hub published (expected {algorithm} {etag})")
    return {"path": str(relative), "ok": True, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256, "source_hash_algorithm": algorithm, "source_hash": expected}


def fingerprint(provider, repo, revision, files):
    """The download's identity: its source and each file's size and source hash."""
    listed = [{"path": f["path"], "size": f["bytes"], "hash_algorithm": f["source_hash_algorithm"],
               "expected_hash": f["source_hash"]} for f in files]
    identity = {"provider": provider, "repo": repo, "revision": revision, "files": listed}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def directory_receipt(directory, repo, revision, provider="huggingface"):
    """The receipt of a downloaded directory and the files below it it does not list."""
    root = Path(directory).absolute()
    present = sorted(p.relative_to(root) for p in root.rglob("*")
                     if p.is_file() and p.name != RECEIPT and not p.relative_to(root).is_relative_to(HF_RECORDS))
    if provider == "huggingface":
        records = {}
        for path in sorted((root / HF_RECORDS).rglob("*.metadata")):
            relative = path.relative_to(root / HF_RECORDS)
            relative = relative.with_name(relative.name[:-len(".metadata")])
            records[relative] = hub_record(root, relative)
        if not records:
            raise ValueError(f"{root} has no Hugging Face download records; download it with "
                             "`hf download --local-dir`, or name the --provider it came from")
        listed = sorted(records)
        missing = [str(p) for p in listed if not (root / p).is_file()]
        if missing:
            raise ValueError(f"downloaded files are missing: {missing[:5]}")
    else:
        records, listed = {}, present
    if not listed:
        raise ValueError(f"{root} has no files")
    files = [verify(root / p, p, records.get(p), revision) for p in listed]
    if records:  # every file is from this revision: record its full commit
        revision = next(iter(records.values()))[0]
    receipt = {"status": "verified", "provider": provider, "repo": repo, "revision": revision,
               "fingerprint": fingerprint(provider, repo, revision, files),
               "expected_bytes": sum(f["bytes"] for f in files), "file_count": len(files), "files": files}
    return receipt, [str(p) for p in present if p not in set(listed)]


def file_receipt(file, repo, revision):
    """The single-file receipt: the resolved file and its identity."""
    file = Path(file).absolute()
    target = file.resolve()
    record, relative = None, Path(file.name)
    for parent in file.parents:
        candidate = file.relative_to(parent)
        record = hub_record(parent, candidate)
        if record is not None:
            relative = candidate
            break
    item = verify(target, relative, record, revision)
    return {"status": "verified", "path": str(target), "sha256": item["sha256"], "bytes": item["bytes"],
            "mtime_ns": item["mtime_ns"], "repo": repo, "revision": record[0] if record else revision,
            "file": str(relative), "source_hash_algorithm": item["source_hash_algorithm"],
            "source_hash": item["source_hash"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", type=Path, help="the downloaded checkpoint directory")
    parser.add_argument("--repo", required=True, help="the repository the files came from")
    parser.add_argument("--revision", required=True, help="the revision downloaded (a full commit for Hugging Face)")
    parser.add_argument("--provider", default="huggingface", help="huggingface (default), modelscope, gcs, ...")
    parser.add_argument("--file", type=Path, help="write the single-file receipt of this file instead")
    parser.add_argument("--out", type=Path, help="with --file: where to write the receipt")
    parser.add_argument("--force", action="store_true", help="replace an existing receipt")
    args = parser.parse_args(argv)
    if (args.directory is None) == (args.file is None) or (args.file is not None) != (args.out is not None):
        parser.error("give either DIR, or --file with --out")
    out = args.out if args.file is not None else args.directory / RECEIPT
    if out.exists() and not args.force:
        parser.error(f"{out} exists; pass --force to replace it")
    if args.file is not None:
        receipt, uncovered = file_receipt(args.file, args.repo, args.revision), []
    else:
        receipt, uncovered = directory_receipt(args.directory, args.repo, args.revision, args.provider)
    write_json(out, receipt)
    print(json.dumps({"receipt": str(out.absolute()), "fingerprint": receipt.get("fingerprint"),
                      "files": receipt.get("file_count", 1), "not_listed": uncovered}, indent=2))


if __name__ == "__main__":
    main()
