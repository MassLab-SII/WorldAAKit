"""A Cosmos 3 LIBERO action policy in the model's own session: cosmos-framework's unchanged
action model service, with a strict check of the loaded weights.

A release's binding selects the loader: a safetensors (diffusers) export or a distributed (DCP)
checkpoint, optionally with EMA weights. Each call builds exactly the request cosmos-framework's
closed-loop client sends its HTTP action server (the two views side by side, the prompt with the
view layout) and passes it to the service.
"""

import itertools
import json
import os
import sys
from pathlib import Path

from worldaakit.harness.episodes import atomic_json, capture_rng, digest
from worldaakit.io import digest_file

from . import preprocessing
from .binding import RELEASES, SUPER_PARALLELISM, validate_binding


def verify_safetensors(model, checkpoint):
    import torch
    from cosmos_framework.inference.model import (
        _diffusers_to_net_key,
        _diffusers_weight_map,
        _is_diffusers_model_weight_path,
        _normalize_diffusers_target_key,
    )
    from safetensors import safe_open

    actual = {
        _normalize_diffusers_target_key(k): v for k, v in model.net.state_dict().items()
    }
    mapping = {}
    unused_vision = []
    has_visual = any(k.startswith("language_model.visual.") for k in actual)
    for source, rel in _diffusers_weight_map(Path(checkpoint)).items():
        key = _diffusers_to_net_key(source, rel)
        if rel.startswith("vision_encoder/") and not has_visual:
            unused_vision.append(source)
            continue
        if key is None and _is_diffusers_model_weight_path(rel):
            raise ValueError("unmapped model tensor: " + source)
        if key is not None:
            assert key not in mapping or mapping[key] == (source, rel), (
                "duplicate source mapping"
            )
            mapping[key] = (source, rel)
    assert set(actual) == set(mapping), str(
        {
            "missing": sorted(set(actual) - set(mapping))[:12],
            "unused": sorted(set(mapping) - set(actual))[:12],
        }
    )
    assert any(k.startswith("action2llm.") for k in actual) and any(
        k.startswith("llm2action.") for k in actual
    )
    tensors = 0
    elements = 0
    for rel in sorted({x[1] for x in mapping.values()}):
        with safe_open(str(Path(checkpoint) / rel), framework="pt", device="cpu") as f:
            for key, (source, filename) in mapping.items():
                if filename != rel:
                    continue
                target = actual[key]
                if hasattr(target, "full_tensor"):
                    target = target.full_tensor()
                saved = f.get_tensor(source)
                observed = target.detach().cpu()
                assert observed.shape == saved.shape and torch.equal(
                    observed, saved.to(observed.dtype)
                ), "loaded tensor mismatch: " + key
                tensors += 1
                elements += saved.numel()
        print(
            json.dumps(
                {"phase": "verified_loaded_shard", "path": rel, "tensors": tensors}
            ),
            flush=True,
        )
    return {
        "status": "passed",
        "tensors": tensors,
        "elements": elements,
        "comparison": "all net tensor values after explicit conversion from checkpoint to runtime dtype",
        "missing": [],
        "unused": [],
        "unused_packaged_vision_tensors": len(unused_vision),
        "unused_packaged_vision_keys_sha256": digest(sorted(unused_vision)),
        "unused_vision_reason": "checkpoint config omits include_visual; official action path conditions on VAE latents"
        if unused_vision
        else None,
    }


def dcp_dir(b):
    return str(Path(b["checkpoint_view"]) / "model")


def load_ema_into_net(model, b):
    # Same semantics as the official MODULE/DCP path (load_model_from_checkpoint(load_ema_to_reg=True)):
    # EMA tensors are copied into the regular net parameters, cast to the runtime dtype.
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    dcp.load(
        {"net_ema." + k: v for k, v in model.net.state_dict().items()},
        storage_reader=FileSystemReader(dcp_dir(b)),
        no_dist=True,
    )


def verify_dcp(model, b):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    prefix = b["weights"] + "."
    meta = FileSystemReader(dcp_dir(b)).read_metadata().state_dict_metadata
    actual = model.net.state_dict()
    saved_keys = sorted(k[len(prefix) :] for k in meta if k.startswith(prefix))
    assert set(saved_keys) == set(actual), str(
        {
            "missing": sorted(set(actual) - set(saved_keys))[:12],
            "unused": sorted(set(saved_keys) - set(actual))[:12],
        }
    )
    assert any(k.startswith("action2llm.") for k in actual) and any(
        k.startswith("llm2action.") for k in actual
    )
    tensors = 0
    elements = 0
    for k in saved_keys:
        m = meta[prefix + k]
        buf = {prefix + k: torch.empty(m.size, dtype=m.properties.dtype)}
        dcp.load(buf, storage_reader=FileSystemReader(dcp_dir(b)), no_dist=True)
        target = actual[k]
        if hasattr(target, "full_tensor"):
            target = target.full_tensor()
        observed = target.detach().cpu()
        saved = buf[prefix + k]
        assert observed.shape == saved.shape and torch.equal(
            observed, saved.to(observed.dtype)
        ), "loaded tensor mismatch: " + k
        tensors += 1
        elements += saved.numel()
    print(
        json.dumps(
            {
                "phase": "verified_loaded_dcp",
                "source_prefix": prefix,
                "tensors": tensors,
            }
        ),
        flush=True,
    )
    return {
        "status": "passed",
        "tensors": tensors,
        "elements": elements,
        "source_prefix": prefix,
        "comparison": "all net tensor values equal the DCP tensors converted to runtime dtype",
        "missing": [],
        "unused": [],
    }


def verify_direct_ema(loaded):
    """Require the complete value check from the bound Super framework's buffered EMA loader."""
    assert loaded is not None, "direct EMA verification receipt missing"
    assert loaded["status"] == "passed" and loaded["source_prefix"] == "net_ema."
    assert loaded["verification_method"] == "ema_single_read_final_local_values_sha256_v1"
    assert loaded["tensors"] == 1425 and loaded["elements"] == 64019071168, "incomplete Super weights"
    assert loaded["missing"] == [] and loaded["unused"] == [], "Super EMA keys do not match"
    return dict(loaded)


def load_super_service(native, args):
    """Capture the native loader's return value for the net actually served, without a legacy hook."""
    from cosmos_framework.inference import verified_ema

    original, receipts = verified_ema.load_verified_ema, []

    def record(net, *arguments, **kwargs):
        receipt = original(net, *arguments, **kwargs)
        receipts.append((net, receipt))
        return receipt

    verified_ema.load_verified_ema = record
    try:
        service = native.ActionModelService(args)
    finally:
        verified_ema.load_verified_ema = original
    assert len(receipts) == 1 and receipts[0][0] is service.model.net, "served model has no unique EMA load receipt"
    return service, verify_direct_ema(receipts[0][1])


def distributed_load_receipt(loaded, directory, dist):
    """Keep each rank's full evidence, but exclude loading times from the reusable model identity."""
    rank = dist.get_rank()
    atomic_json(directory / f"rank{rank}-model-load-verification.json", loaded)
    stable = {key: value for key, value in loaded.items()
              if key not in {"read_seconds", "verify_seconds", "total_seconds"}}
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, {"rank": rank, "model_load": stable})
    assert [row["rank"] for row in ranks] == [0, 1], "incomplete Super model ranks"
    result = {"status": "passed", "parallelism": SUPER_PARALLELISM, "ranks": ranks}
    if rank == 0:
        atomic_json(directory / "model-load-verification.json", result)
    dist.barrier()


class Policy:
    """Release ``model_id`` loaded from its binding file, keeping its own evidence in ``directory``."""

    def __init__(self, model_id, binding, directory, *, rank=0):
        b, binding_hash = validate_binding(binding, model_id)
        release = RELEASES[model_id]
        dcp = release.checkpoint == "dcp"
        distributed = release.world_size > 1
        if dcp:
            # DCP metadata in these releases was pickled under Python 3.13 (pathlib._local); the
            # runtime is 3.12. Installed before anything loads the policy.
            import pathlib

            sys.modules.setdefault("pathlib._local", pathlib)
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(out / "compile-cache"))
        os.environ.setdefault("XDG_CACHE_HOME", str(out / "cache"))
        from importlib.metadata import version

        import torch

        assert version("torch") == "2.10.0+cu128" and version("transformers") == "4.57.6"
        import flash_attn_3_nv

        assert (
            os.environ.get("I4_ATTN_BACKENDS") == "flash3"
            and version("flash-attn-3-nv") == "1.0.3+cu128.torch210"
        )
        assert Path(flash_attn_3_nv.__file__).is_relative_to(Path(b["attention"]["root"]))
        from cosmos_framework.inference.common.args import CheckpointOverrides
        from cosmos_framework.scripts import action_policy_server_libero as native

        torch.set_num_threads(4)

        # The action service calls model.generate_samples_from_batch directly; its unused
        # text/video guardrail runners do not participate in this path.
        class OfflineActionArgs(native.ActionServerArgs):
            def build_setup_overrides(self):
                s = super().build_setup_overrides()
                s.guardrails = False
                s.vlm_processor_from_checkpoint = True
                s.use_torch_compile = False
                s.use_cuda_graphs = False
                if distributed:
                    for key, value in SUPER_PARALLELISM.items():
                        if key != "world_size":
                            setattr(s, key, value)
                return s

        args = OfflineActionArgs(
            checkpoint=CheckpointOverrides(
                checkpoint_path=b["checkpoint_view"],
                config_file=b["runtime_config"]["path"],
            ),
            output_dir=out / (f"native-rank{rank}" if distributed else "native"),
            sampler="unipc",
            seed=0,
            guidance=1.0,
            num_steps=30,
            fps=20,
            action_chunk_size=16,
            max_action_dim=64,
            raw_action_dim=10,
            action_stats_path=Path(b["normalization"]["path"]),
            action_normalization="quantile_rot",
            format_prompt_as_json=True,
            host="127.0.0.1",
            port=0,
            http_400_on_error=True,
        )
        if distributed:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            os.environ["WORLDAAKIT_VERIFIED_EMA_LOAD"] = "1"
            self.service, loaded = load_super_service(native, args)
        else:
            self.service = native.ActionModelService(args)
        assert (
            self.service.format_prompt_as_json and self.service.action_normalization == "quantile_rot"
        )
        if distributed:
            import torch.distributed as dist

            assert dist.get_world_size() == release.world_size and dist.get_rank() == rank
            for key, value in SUPER_PARALLELISM.items():
                if key != "world_size":
                    assert getattr(self.service.setup_args, key) == value, "Super parallelism changed"
            distributed_load_receipt(loaded, out, dist)
        elif dcp:
            if b["weights"] == "net_ema":
                load_ema_into_net(self.service.model, b)
            loaded = verify_dcp(self.service.model, b)
        else:
            loaded = verify_safetensors(self.service.model, b["checkpoint_view"])
        if not distributed:
            atomic_json(out / "model-load-verification.json", loaded)
        self.identity = {
            "model_revision": b["model_revision"],
            "framework_revision": b["framework_revision"],
            "binding_sha256": binding_hash,
            "model_load_sha256": digest_file(out / "model-load-verification.json"),
            "policy_source_sha256": digest_file(Path(native.__file__)),
            "preprocessing_source_sha256": digest_file(Path(preprocessing.__file__)),
        }
        self.requests = itertools.count(1)

    def infer(self, inputs):
        """One action chunk for LIBERO's rotated agentview and wrist frames and the instruction."""
        import numpy as np
        from PIL import Image

        views = [np.asarray(Image.open(inputs[name].uri).convert("RGB")) for name in ("image", "wrist_image")]
        request = {"image": preprocessing.encode_images(views),
                   "prompt": preprocessing.augment_prompt(str(inputs["prompt"].data)),
                   "domain_name": "libero", "image_size": 256, "request_id": next(self.requests)}
        before = digest(capture_rng(cuda=True))
        actions = self.service.predict_policy(request)["action"]
        if digest(capture_rng(cuda=True)) != before:
            raise RuntimeError("the policy changed the process RNG, so its answers would depend on call order")
        return actions
