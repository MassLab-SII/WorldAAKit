"""Prepare the binding file of ``cosmos3-nano-liberoall`` from the downloaded public assets, on CPU.

    python -m worldaakit.models._backends.cosmos3_policy.libero.prepare --framework COSMOS_FRAMEWORK \\
        --checkpoint NANO_SNAPSHOT --vae WAN2.2_VAE --attention-root FLASH_ATTN_3 --output NEW_DIR

Run it in the model's environment. It verifies the Hub snapshot file by file (``nano_files.json``),
the cosmos-framework checkout (clean, at the release's revision), the Wan2.2 VAE and the
flash-attn-3 overlay, then writes the runtime config, a checkpoint view (symlinks, plus the
converted audio tokenizer), their receipts and ``binding.json``, which ``validate_binding``
accepts. Weights are never modified; pass the binding as the model option ``binding``.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from worldaakit.io import digest_file, write_json

from .binding import RELEASES, SETTINGS, validate_binding

MODEL = "cosmos3-nano-liberoall"
MANIFEST = Path(__file__).with_name("nano_files.json")  # the release's 37 Hub files and their hashes
VAE_SHA256 = "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
ATTENTION = ("flash-attn-3-nv", "1.0.3+cu128.torch210")
RUNTIME = {"torch": "2.10.0", "transformers": "4.57.6"}
NORMALIZATION = "cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"


def item(path):
    """What the binding records about an asset: path, size, mtime and checksum."""
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
            "sha256": digest_file(path)}


def _git_blob(path, size):
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(root, manifest):
    """The receipt of a snapshot whose every file matches ``manifest`` (Hub size and hash)."""
    records = []
    for row in manifest["files"]:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe checkpoint path")
        path = Path(root) / relative
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"missing or truncated checkpoint asset: {relative}")
        hashes = {"sha256": digest_file, "git-sha1": lambda p: _git_blob(p, row["bytes"])}
        if row["hash_algorithm"] not in hashes:
            raise ValueError("unsupported checkpoint hash algorithm")
        if hashes[row["hash_algorithm"]](path) != row["expected_hash"]:
            raise ValueError(f"checkpoint checksum mismatch: {relative}")
        records.append({**row, "mtime_ns": path.stat().st_mtime_ns, "verified": True})
    return {"status": "verified", "revision": manifest["revision"], "files": records}


def source_manifest(root, revision):
    """The tracked files of a clean cosmos-framework checkout at ``revision``, by checksum."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    if git("rev-parse", "HEAD").decode().strip() != revision:
        raise ValueError("cosmos-framework is not at the pinned revision")
    if git("diff", "--name-only", "HEAD").strip():
        raise ValueError("cosmos-framework tracked source has local changes")
    paths = [Path(root) / name for name in git("ls-files", "-z").decode().split("\0") if name]
    return {"revision": revision,
            "files": [{"path": str(p.relative_to(root)), "sha256": digest_file(p)} for p in paths if p.is_file()]}


def attention_manifest(root):
    """The flash-attn-3 overlay installed below ``root``, file by file."""
    name, version = ATTENTION
    matches = [d for d in importlib.metadata.distributions(path=[str(root)])
               if d.metadata.get("Name", "").lower().replace("_", "-") == name]
    if len(matches) != 1 or matches[0].version != version:
        raise ValueError(f"attention root must contain {name} {version}")
    files = [path.relative_to(root) for path in ((Path(root) / rel).resolve() for rel in matches[0].files or ())
             if path.is_file() and path.is_relative_to(root) and "__pycache__" not in path.parts]
    if not files:
        raise ValueError("attention distribution has no auditable files")
    return {"status": "prepared", "backend": "flash3", "version": version, "root": str(root),
            "files": [{"path": str(path), "sha256": digest_file(Path(root) / path)} for path in files]}


def prepare(framework, checkpoint, vae, attention, output, *, manifest=None):
    """Write the binding of the Nano release below ``output`` (a new directory); returns its path."""
    from .prepare_config import prepare_config

    release = RELEASES[MODEL]
    framework, checkpoint, vae, attention, output = (Path(p).expanduser().resolve()
                                                     for p in (framework, checkpoint, vae, attention, output))
    if output.exists():
        raise ValueError("choose a new output directory for this immutable binding")
    manifest = manifest or json.loads(MANIFEST.read_text())
    if manifest["revision"] != release.revision:
        raise ValueError("the checkpoint manifest names another revision")
    receipt = verify_checkpoint(checkpoint, manifest)
    source = source_manifest(framework, release.framework)
    overlay = attention_manifest(attention)
    if digest_file(vae) != VAE_SHA256:
        raise ValueError("Wan2.2 VAE checksum differs from the evaluated release")
    for package, version in RUNTIME.items():
        if importlib.metadata.version(package).split("+")[0] != version:
            raise ValueError(f"the policy runtime requires {package} {version}")
    output.mkdir(parents=True)
    sys.path[:0] = [str(attention), str(framework)]
    os.environ.update(COSMOS_TRAINING="0", COSMOS_INTERNAL="0", HF_HUB_OFFLINE="1")
    prepare_config(checkpoint / "config.json", checkpoint, vae, output / "config.json")
    view = output / "checkpoint-view"
    for row in receipt["files"]:
        link = view / row["path"]
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(output / "config.json" if row["path"] == "config.json" else checkpoint / row["path"])
    from cosmos_framework.inference.common.checkpoints import _materialize_avae_ckpt

    _materialize_avae_ckpt(str(view / "sound_tokenizer"))
    query = ("import importlib.metadata,json;print(json.dumps(sorted((d.metadata['Name'],d.version) "
             "for d in importlib.metadata.distributions())))")
    freeze = {"policy_python": sys.executable,
              "policy_packages": json.loads(subprocess.check_output([sys.executable, "-c", query]))}
    for name, value in (("checkpoint-receipt", receipt), ("framework-manifest", source),
                        ("attention", overlay), ("runtime-freeze", freeze)):
        write_json(output / f"{name}.json", value)
    binding = {
        "model_revision": release.revision, "framework_revision": release.framework,
        "checkpoint_original": str(checkpoint), "checkpoint_view": str(view),
        "checkpoint_receipt": item(output / "checkpoint-receipt.json"), "runtime_config": item(output / "config.json"),
        "normalization": item(framework / NORMALIZATION), "runtime_freeze": item(output / "runtime-freeze.json"),
        "vae": item(vae), "framework_source": str(framework),
        "framework_manifest": item(output / "framework-manifest.json"),
        "attention": {**item(output / "attention.json"), "root": str(attention)},
        "protocol": SETTINGS,
        "auxiliary_audio_files": [item(p) for p in sorted((view / "sound_tokenizer").iterdir())
                                  if p.is_file() and not p.is_symlink()],
    }
    write_json(output / "binding.json", binding)
    validate_binding(output / "binding.json", MODEL)
    return output / "binding.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("framework", "checkpoint", "vae", "attention-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    binding = prepare(args.framework, args.checkpoint, args.vae, args.attention_root, args.output)
    _, fingerprint = validate_binding(binding, MODEL)
    print(json.dumps({"binding": str(binding), "sha256": fingerprint, "weights_modified": False}, indent=2))


if __name__ == "__main__":
    main()
