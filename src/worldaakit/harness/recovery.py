"""Provenance for reusing native episodes: checkpoint, model and source identities, and how a
policy's sampling state carries across episodes. A benchmark builds its episode-store identity
from these."""
import json
from pathlib import Path

from worldaakit.harness.episodes import digest
from worldaakit.sources import MARKER

# How a policy's sampling randomness behaves across episodes: its endpoint's ``policy_rng``
# constraint. ``per_call_seed``: every sample follows from the request, so there is nothing to
# carry. Any other value names the format of the state the model's ``sampling_state()`` returns,
# which a harness saves and restores as it is to resume or retry an episode exactly. A policy
# that declares nothing cannot be resumed mid-task.
PER_CALL_SEED = "per_call_seed"


def keeps_sampling_state(rng):
    """Whether a policy whose ``policy_rng`` is ``rng`` samples from state a harness must carry."""
    return rng is not None and rng != PER_CALL_SEED


def checkpoint_identity(checkpoint):
    root = Path(checkpoint).resolve()
    while not (root / ".massworld-download-complete.json").is_file():
        if root == root.parent:
            raise ValueError("episode recovery requires a verified checkpoint receipt")
        root = root.parent
    receipt = json.loads((root / ".massworld-download-complete.json").read_text())
    if receipt.get("status") != "verified" or not receipt.get("files"):
        raise ValueError("checkpoint download is not verified")
    for item in receipt["files"]:
        path = root / item["path"]
        if (not item.get("ok") or not path.is_file() or path.stat().st_size != item["bytes"]
                or path.stat().st_mtime_ns != item["mtime_ns"]):
            raise ValueError(f"checkpoint changed since verification: {path}")
    return {"root": str(root), "fingerprint": receipt["fingerprint"],
            "selected_checkpoint": str(Path(checkpoint).resolve())}


def verified_checkpoint(checkpoint):
    """``checkpoint_identity`` of a checkpoint with a download receipt, ``None`` without one."""
    root = Path(checkpoint).resolve()
    if not any((path / ".massworld-download-complete.json").is_file() for path in (root, *root.parents)):
        return None
    return checkpoint_identity(checkpoint)


def resumable_model(identity):
    """The handle identity a resumable episode store is keyed by: the model must report what
    identifies its answers (``ModelAdapter.content_identity``)."""
    if not identity or not identity.get("content"):
        raise ValueError("episode recovery requires a model that reports its content identity")
    return identity


def source_identity(root):
    record = json.loads((Path(root) / MARKER).read_text())
    return record.get("source_fingerprint") or digest(record)
