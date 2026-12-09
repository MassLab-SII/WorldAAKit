# Adapted from PhyGround 222c77403e30f7fa1b663834379cac1d5122fc42 (CC BY 4.0).
# Changes: local paths, deferred imports, locked cache and atomic publication; the caller passes the revision.
"""Merge every released PhyJudge LoRA target into the base checkpoint before vLLM serves it."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

_MANIFEST = "worldaakit-merge.json"


def _shards(base_dir: Path) -> list[str]:
    index = base_dir / "model.safetensors.index.json"
    if index.is_file():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return ["model.safetensors"]


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path, *, source=None) -> None:
    """Apply the upstream FP32 delta, preserving base tensor names and dtypes."""
    from safetensors.torch import load_file, save_file

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("use_dora"):
        raise ValueError("DoRA adapters are not supported by the official merge")
    rank, alpha = config["r"], config["lora_alpha"]
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    deltas = {}
    for key, lora_a in weights.items():
        if key.endswith(".lora_A.weight"):
            prefix = key.removesuffix(".lora_A.weight")
            target = prefix.removeprefix("base_model.model.") + ".weight"
            deltas[target] = (lora_a, weights[f"{prefix}.lora_B.weight"])
    if not deltas:
        raise ValueError("PhyJudge adapter contains no LoRA weight pairs")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=out_dir.name + ".tmp-", dir=out_dir.parent)
    )
    try:
        merged = set()
        for shard in _shards(base_dir):
            tensors = load_file(str(base_dir / shard))
            for name, weight in tensors.items():
                if name in deltas:
                    lora_a, lora_b = deltas[name]
                    delta = scale * (lora_b.float() @ lora_a.float())
                    tensors[name] = (weight.float() + delta).to(weight.dtype)
                    merged.add(name)
            save_file(tensors, str(temporary / shard), metadata={"format": "pt"})
            print(f"PhyJudge merge: {shard} done", flush=True)
            del tensors

        missing = sorted(set(deltas) - merged)
        if missing:
            raise RuntimeError(
                f"{len(missing)} LoRA targets not found in the base checkpoint: {missing[:3]}"
            )
        for item in base_dir.iterdir():
            if (
                item.is_file()
                and item.suffix != ".safetensors"
                and not item.name.startswith(".")
            ):
                shutil.copy(item, temporary / item.name)
        if source is not None:
            (temporary / _MANIFEST).write_text(json.dumps(source, indent=2) + "\n")
        # Publish weights, tokenizer, index and completion marker together.
        temporary.rename(out_dir)
        print(f"PhyJudge merge: {len(merged)} LoRA modules -> {out_dir}", flush=True)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def ensure_merged_judge(base, adapter, output=None, *, revision: str) -> Path:
    """Share one completed merge across GPU workers; never trust config alone. ``revision`` names
    the released adapter and merge recipe; it is part of the cache key."""
    base_dir, adapter_dir = Path(base).resolve(), Path(adapter).resolve()
    base_files = ["config.json", *_shards(base_dir)]
    if (base_dir / "model.safetensors.index.json").is_file():
        base_files.append("model.safetensors.index.json")
    inputs = []
    for directory, names in (
        (base_dir, base_files),
        (adapter_dir, ["adapter_config.json", "adapter_model.safetensors"]),
    ):
        for name in names:
            path = directory / name
            stat = path.stat()
            inputs.append([str(path), stat.st_size, stat.st_mtime_ns])
    source = {"revision": revision, "inputs": inputs}
    digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    if output:
        out_dir = Path(output).expanduser().resolve()
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        out_dir = cache / "phyjudge" / f"{adapter_dir.name}-{digest}-merged"
    if out_dir in (base_dir, adapter_dir):
        raise ValueError(
            "merged must differ from the base and adapter directories"
        )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with out_dir.with_name(out_dir.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = out_dir / _MANIFEST
        if manifest.is_file() and json.loads(manifest.read_text()) == source:
            required = [out_dir / name for name in base_files]
            if all(path.is_file() and path.stat().st_size > 0 for path in required):
                return out_dir
        if out_dir.exists():
            raise RuntimeError(
                f"PhyJudge merge cache is incomplete or uses different inputs: {out_dir}; "
                "choose a new merged directory"
            )
        merge(base_dir, adapter_dir, out_dir, source=source)
    return out_dir
