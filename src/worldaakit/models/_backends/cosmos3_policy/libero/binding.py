"""The pinned Cosmos 3 LIBERO releases and the integrity of their binding files.

A binding file (prepared next to the checkpoint) names every asset a release's action server
runs with: the checkpoint and its derived view, the runtime config, the action normalization,
the cosmos-framework source and its manifest, the VAE and the attention overlay.
"""

import json
from pathlib import Path
from typing import NamedTuple

from worldaakit.harness.episodes import digest
from worldaakit.io import digest_file

# The native settings the action server runs with (cosmos-framework's closed-loop LIBERO
# recipe); it reports them in get_info()["protocol"] and the binding records them.
SETTINGS = {
    "model_seed": 0, "simulation_seed": 0, "sampler": "unipc", "num_steps": 30, "guidance": 1.0,
    "fps": 20, "action_chunk_size": 16, "action_horizon": 0, "raw_action_dim": 10,
    "max_action_dim": 64, "action_normalization": "quantile_rot", "format_prompt_as_json": True,
    "camera": ["agentview", "wrist"], "image_size": 256, "env_image_size": 256, "rotate_180": True,
    "flip_images": False, "warmup_steps": 10, "action_space": "frame_wise_relative",
    "rotation_space": "6d", "gripper_mode": "zero_one", "native_horizon_includes_warmup": True,
    "num_envs": 1,
}


class Release(NamedTuple):
    revision: str     # Hugging Face revision or the completed training job and checkpoint
    framework: str    # cosmos-framework revision of its LIBERO recipe
    checkpoint: str   # "diffusers" (safetensors export) or "dcp" (distributed checkpoint)
    training_nodes: int = 0
    world_size: int = 1


RELEASES = {
    "cosmos3-nano-liberoall": Release(
        "64798337c642c53f9e22332554ae92f76a86cf04", "f44bc4775e748a7c61abc1c4a919c9449d1e5985", "diffusers"),
    # NVIDIA/cosmos-framework PR #278 head (Edge LIBERO recipe), based on cf5d68c like the Nano runtime.
    "cosmos3-edge-libero10-ubr": Release(
        "cf185ad9cb463ee5ba5bfa053e5328e6111d66f8", "0c60e9800886b0e1279b8d1c607d2bdd4639d8c4", "dcp"),
    "cosmos3-edge-liberoall-mango-iter2800": Release(
        "0088c7ba51134324b0984e11c9b1ca87ff20283f", "0c60e9800886b0e1279b8d1c607d2bdd4639d8c4", "dcp"),
    "cosmos3-edge-selftrained-liberoall-iter5000-ema": Release(
        "mw-cosmos3-edge-libero-train-1015-r001:iter_000005000:net_ema",
        "f44bc4775e748a7c61abc1c4a919c9449d1e5985", "dcp", training_nodes=1),
    "cosmos3-super-selftrained-liberoall-iter5000-ema": Release(
        "mw-cosmos3-super-libero-train-1014-r001:iter_000005000:net_ema",
        "f44bc4775e748a7c61abc1c4a919c9449d1e5985", "dcp", training_nodes=2, world_size=2),
}
SUPER_PARALLELISM = {"world_size": 2, "dp_shard_size": 2, "dp_replicate_size": 1, "cp_size": 2, "cfgp_size": 1}
# Assets checked by size, mtime and checksum; the VAE is checked by size and mtime only.
ASSETS = {"diffusers": ("runtime_config", "normalization", "runtime_freeze", "framework_manifest", "attention"),
          "dcp": ("runtime_config", "config_changes", "normalization", "framework_manifest", "attention")}


def _require(condition: bool, message: str = "") -> None:
    if not condition:
        raise AssertionError(message)


def _unchanged(row, name, checksum=True):
    p = Path(row["path"])
    _require(
        p.is_file()
        and p.stat().st_size == row["bytes"]
        and p.stat().st_mtime_ns == row["mtime_ns"],
        name + " asset changed",
    )
    if checksum:
        _require(digest_file(p) == row["sha256"], name + " checksum changed")


def validate_binding(path, model_id):
    """Check the binding of release ``model_id`` and every asset it names; returns the binding
    and its digest."""
    release = RELEASES[model_id]
    b = json.loads(Path(path).read_text())
    _require(
        b["model_revision"] == release.revision
        and b["framework_revision"] == release.framework
    )
    _require(b["protocol"] == SETTINGS)
    if release.checkpoint == "dcp":
        _require(b["model_id"] == model_id and b["weights"] in ("net", "net_ema"))
    if release.training_nodes:
        _require(b["weights"] == "net_ema" and b["checkpoint_iteration"] == 5000, "expected iter5000 EMA weights")
        _require(Path(b["checkpoint_original"]).name == "iter_000005000", "wrong training checkpoint")
        training = b["training_completion"]
        _require(training["status"] == "verified" and training["job"] == release.revision.split(":")[0])
        exits = training["exits"]
        _require(len(exits) == release.training_nodes, "incomplete training exits")
        if release.training_nodes > 1:
            _require({r["value"]["node_rank"] for r in exits} == set(range(release.training_nodes)), "training node ranks")
        for row in exits:
            _require(digest_file(Path(row["path"])) == row["sha256"], "training exit checksum changed")
            _require(json.loads(Path(row["path"]).read_text()) == row["value"], "training exit value changed")
            _require(row["value"]["rc"] == 0, "training did not exit successfully")
        _unchanged(b["auxiliary_assets"], "auxiliary_assets")
        for row in json.loads(Path(b["auxiliary_assets"]["path"]).read_text())["files"]:
            _unchanged(row, "auxiliary asset", checksum=False)
    if release.world_size > 1:
        _require(b["parallelism"] == SUPER_PARALLELISM, "Super requires the verified two-rank layout")
        loading = b["loading_optimization"]
        _require(loading["version"] == "buffered-parallel-ema-read-v1" and loading["changes_inference_or_seed"] is False)
        _require(Path(loading["source_manifest"]).resolve() == Path(b["framework_manifest"]["path"]).resolve())
    for k in ASSETS[release.checkpoint]:
        _unchanged(b[k], k)
    _unchanged(b["vae"], "vae", checksum=False)
    manifest = json.loads(Path(b["framework_manifest"]["path"]).read_text())
    _require(manifest["revision"] == release.framework)
    for row in manifest["files"]:
        _require(
            digest_file(Path(b["framework_source"]) / row["path"]) == row["sha256"],
            "framework source changed: " + row["path"],
        )
    receipt = Path(b["checkpoint_receipt"]["path"])
    _require(digest_file(receipt) == b["checkpoint_receipt"]["sha256"])
    c = json.loads(receipt.read_text())
    _require(c["status"] == "verified" and c["revision"] == release.revision)
    if release.training_nodes:
        _require(c["iteration"] == 5000 and c["weights"] == "net_ema", "checkpoint receipt is not iter5000 EMA")
    if release.checkpoint == "diffusers":
        _require(len(c["files"]) == 37)
    for row in c["files"]:
        p = Path(b["checkpoint_original"]) / row["path"]
        _require(
            row["verified"]
            and p.is_file()
            and p.stat().st_size == row["bytes"]
            and p.stat().st_mtime_ns == row["mtime_ns"],
            "checkpoint changed: " + row["path"],
        )
        if release.checkpoint == "diffusers":
            view = Path(b["checkpoint_view"]) / row["path"]
            expected = (
                Path(b["runtime_config"]["path"]) if row["path"] == "config.json" else p
            )
            _require(
                view.is_symlink() and view.resolve() == expected.resolve(),
                "derived checkpoint view changed: " + row["path"],
            )
    if release.checkpoint == "diffusers":
        for row in b["auxiliary_audio_files"]:
            p = Path(row["path"])
            _require(
                p.is_file()
                and p.stat().st_size == row["bytes"]
                and p.stat().st_mtime_ns == row["mtime_ns"],
                "derived audio asset changed",
            )
    else:
        metadata = (Path(b["checkpoint_view"]) / "model/.metadata").resolve()
        _require(
            any(
                (Path(b["checkpoint_original"]) / r["path"]).resolve() == metadata
                for r in c["files"]
            ),
            "DCP metadata missing from receipt",
        )
        for link in b["view_links"]:
            view = Path(b["checkpoint_view"]) / link["link"]
            _require(
                view.is_symlink() and view.resolve() == Path(link["target"]).resolve(),
                "derived checkpoint view changed: " + link["link"],
            )
    attention = json.loads(Path(b["attention"]["path"]).read_text())
    _require(
        attention["status"] == "prepared"
        and attention["backend"] == "flash3"
        and attention["version"] == "1.0.3+cu128.torch210"
    )
    _require(attention["root"] == b["attention"]["root"])
    for row in attention["files"]:
        _require(
            digest_file(Path(attention["root"]) / row["path"]) == row["sha256"],
            "attention overlay changed: " + row["path"],
        )
    return b, digest(b)
