import hashlib
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from worldaakit.harness.download_receipt import RECEIPT, main
from worldaakit.harness.recovery import checkpoint_identity, verified_checkpoint

COMMIT = "110b07e4d5581c81520a77419cbb0e9371df231b"


def hub_download(root, files, commit=COMMIT, lfs=("model.safetensors",)):
    """A directory as `hf download --local-dir` leaves it: the files and the Hub's records."""
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        etag = (hashlib.sha256(data).hexdigest() if name in lfs
                else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
        record = root / ".cache/huggingface/download" / (name + ".metadata")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{commit}\n{etag}\n1790668620.97\n")


def run(*argv):
    with redirect_stdout(io.StringIO()) as out:
        main([str(a) for a in argv])
    return json.loads(out.getvalue())


FILES = {"config.json": b"{}", "model.safetensors": b"weights", "tokenizer/tokenizer.json": b"tok"}


class DownloadReceiptTest(unittest.TestCase):
    def test_hub_download_receipt_identifies_and_guards_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ckpt"
            hub_download(root, FILES)
            (root / "notes.txt").write_text("local")
            summary = run(root, "--repo", "org/model", "--revision", COMMIT[:7])
            self.assertEqual(summary["not_listed"], ["notes.txt"])
            receipt = json.loads((root / RECEIPT).read_text())
            self.assertEqual(receipt["revision"], COMMIT)
            self.assertEqual([f["source_hash_algorithm"] for f in receipt["files"]], ["git-sha1", "sha256", "git-sha1"])
            identity = checkpoint_identity(root / "tokenizer")
            self.assertEqual(identity["fingerprint"], receipt["fingerprint"])
            self.assertEqual(verified_checkpoint(root)["fingerprint"], receipt["fingerprint"])
            # Another complete download of the revision has the same fingerprint.
            other = Path(directory) / "other"
            hub_download(other, FILES)
            self.assertEqual(run(other, "--repo", "org/model", "--revision", COMMIT)["fingerprint"],
                             receipt["fingerprint"])
            (root / "model.safetensors").write_bytes(b"retrained")
            with self.assertRaisesRegex(ValueError, "changed since verification"):
                checkpoint_identity(root)
            with self.assertRaises(SystemExit):  # an existing receipt is kept
                run(root, "--repo", "org/model", "--revision", COMMIT)

    def test_files_must_match_the_hub_revision_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hub_download(root / "a", FILES)
            (root / "a/config.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "differs from the file the Hub published"):
                run(root / "a", "--repo", "org/model", "--revision", COMMIT)
            hub_download(root / "b", FILES)
            with self.assertRaisesRegex(ValueError, "downloaded from revision"):
                run(root / "b", "--repo", "org/model", "--revision", "f" * 40)
            (root / "c").mkdir()
            with self.assertRaisesRegex(ValueError, "no Hugging Face download records"):
                run(root / "c", "--repo", "org/model", "--revision", COMMIT)
            self.assertFalse(any((root / name / RECEIPT).exists() for name in "abc"))

    def test_other_providers_list_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in FILES.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
            summary = run(root, "--repo", "org/model", "--revision", "master", "--provider", "modelscope")
            self.assertEqual(summary["files"], 3)
            self.assertEqual(checkpoint_identity(root)["fingerprint"], summary["fingerprint"])

    def test_single_file_receipt_names_the_resolved_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hub_download(root / "repo", {"tokenizer/tokenizer.pth": b"vae"}, lfs=("tokenizer/tokenizer.pth",))
            alias = root / "tokenizer.pth"
            alias.symlink_to(root / "repo/tokenizer/tokenizer.pth")
            run("--file", root / "repo/tokenizer/tokenizer.pth", "--out", root / "receipt.json",
                "--repo", "org/model", "--revision", COMMIT)
            receipt = json.loads((root / "receipt.json").read_text())
            stat = os.stat(alias)
            # The fields Cosmos Policy compares with its vae option.
            self.assertEqual((receipt["status"], Path(receipt["path"]).resolve(), receipt["sha256"],
                              receipt["bytes"], receipt["mtime_ns"]),
                             ("verified", alias.resolve(), hashlib.sha256(b"vae").hexdigest(),
                              stat.st_size, stat.st_mtime_ns))
            self.assertEqual(receipt["file"], "tokenizer/tokenizer.pth")


if __name__ == "__main__":
    unittest.main()
