"""The Nano LIBERO binding preparer: hub hashes are checked file by file, and the binding it writes
is the one the model accepts (``validate_binding``)."""
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest

from worldaakit.models._backends.cosmos3_policy.libero import prepare, prepare_config
from worldaakit.models._backends.cosmos3_policy.libero.binding import RELEASES, validate_binding


def hub_manifest(root, files, revision="pinned"):
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
    return {"revision": revision, "files": [
        {"path": name, "bytes": len(content), "hash_algorithm": "git-sha1" if name.endswith(".json") else "sha256",
         "expected_hash": (hashlib.sha1(f"blob {len(content)}\0".encode() + content) if name.endswith(".json")
                           else hashlib.sha256(content)).hexdigest()}
        for name, content in files.items()]}


def test_the_snapshot_is_verified_by_hub_hash_and_rejects_changes(tmp_path):
    manifest = hub_manifest(tmp_path, {"config.json": b"{}", "weights.bin": b"weights"})
    receipt = prepare.verify_checkpoint(tmp_path, manifest)
    assert receipt["status"] == "verified" and len(receipt["files"]) == 2
    (tmp_path / "weights.bin").write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare.verify_checkpoint(tmp_path, manifest)
    with pytest.raises(ValueError, match="unsafe checkpoint path"):
        prepare.verify_checkpoint(tmp_path, {"files": [{"path": "../outside"}]})


def test_the_released_manifest_lists_the_37_files_of_the_pinned_revision():
    manifest = json.loads(prepare.MANIFEST.read_text())
    assert manifest["revision"] == RELEASES[prepare.MODEL].revision
    assert len(manifest["files"]) == 37


def test_the_prepared_binding_is_the_one_the_model_validates(tmp_path):
    snapshot = tmp_path / "snapshot"
    files = {"config.json": b"{}", "sound_tokenizer/config.json": b'{"audio": 1}',
             **{f"model-{i:02d}.safetensors": bytes([i]) * 8 for i in range(35)}}
    manifest = hub_manifest(snapshot, files, RELEASES[prepare.MODEL].revision)
    framework = tmp_path / "cosmos-framework"
    (framework / prepare.NORMALIZATION).parent.mkdir(parents=True)
    (framework / prepare.NORMALIZATION).write_text("{}")
    vae = tmp_path / "Wan2.2_VAE.pth"
    vae.write_bytes(b"vae")
    attention = tmp_path / "flash-attn-3"
    attention.mkdir()

    def write_config(source, checkpoint, vae_path, output):
        Path(output).write_text(json.dumps({"vae": str(vae_path)}))

    def materialize(directory):
        (Path(directory) / "avae.ckpt").write_bytes(b"converted")

    checkpoints = ModuleType("checkpoints")
    checkpoints._materialize_avae_ckpt = materialize
    modules = {"cosmos_framework": ModuleType("cosmos_framework"),
               "cosmos_framework.inference": ModuleType("inference"),
               "cosmos_framework.inference.common": ModuleType("common"),
               "cosmos_framework.inference.common.checkpoints": checkpoints}
    overlay = {"status": "prepared", "backend": "flash3", "version": prepare.ATTENTION[1],
               "root": str(attention), "files": []}
    with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)), \
            patch.dict("os.environ"), patch.object(prepare, "VAE_SHA256", hashlib.sha256(b"vae").hexdigest()), \
            patch.object(prepare, "RUNTIME", {}), patch.object(prepare_config, "prepare_config", write_config), \
            patch.object(prepare, "source_manifest", lambda root, revision: {"revision": revision, "files": []}), \
            patch.object(prepare, "attention_manifest", lambda root: overlay):
        binding = prepare.prepare(framework, snapshot, vae, attention, tmp_path / "binding", manifest=manifest)
        with pytest.raises(ValueError, match="new output directory"):
            prepare.prepare(framework, snapshot, vae, attention, tmp_path / "binding", manifest=manifest)
    value, _ = validate_binding(binding, prepare.MODEL)
    view = Path(value["checkpoint_view"])
    assert (view / "config.json").resolve() == (tmp_path / "binding/config.json").resolve()
    assert (view / "model-00.safetensors").resolve() == (snapshot / "model-00.safetensors").resolve()
    assert [Path(row["path"]).name for row in value["auxiliary_audio_files"]] == ["avae.ckpt"]
    freeze = json.loads((tmp_path / "binding/runtime-freeze.json").read_text())
    assert set(freeze) == {"policy_python", "policy_packages"}  # the simulator's freeze is the benchmark's
    (snapshot / "model-00.safetensors").write_bytes(b"changed!")
    with pytest.raises(AssertionError, match="checkpoint changed"):
        validate_binding(binding, prepare.MODEL)
