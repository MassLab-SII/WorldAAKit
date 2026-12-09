"""The two-rank FSDP group of a Cosmos 3 policy (``PairEngine``), run under torch.distributed.run:
``python -m torch.distributed.run --nproc-per-node=2 -m <this module> <queue>``. Rank 0 reads each
request from the queue and broadcasts it; both ranks generate, rank 0 writes the answer. Only real
requests enter collectives."""

import datetime
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def verify_weights(model, checksums, rank, directory):
    """Every local FSDP shard bitwise against the export's per-shard checksums (sum and
    position-weighted sum of the BF16 bit patterns)."""
    import torch
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    reference = json.loads(Path(checksums).read_text())["checksums"]
    mod = (1 << 61) - 1
    checked, bad = 0, []
    for key, value in get_model_state_dict(model).items():
        if not key.startswith("net."):
            continue
        local = value.to_local() if hasattr(value, "to_local") else value
        expected = reference.get(key)
        if expected is None:
            bad.append({"key": key, "reason": "missing in reference"})
            continue
        chunks = expected["rank_chunks"]
        # torch.chunk(2) drops an empty tail chunk; FSDP then gives that rank an empty shard.
        want = chunks[rank] if len(chunks) > rank else ([0, 0] if local.numel() == 0 else expected["full"])
        bits = local.detach().contiguous().view(torch.int16).reshape(-1).to(torch.int64) & 0xFFFF
        index = torch.arange(bits.numel(), dtype=torch.int64, device=bits.device) % 1000003
        got = [int(bits.sum().item()), int(((bits * (index + 1)) % mod).sum().item()) % mod]
        del bits, index
        checked += 1
        if got != want:
            bad.append({"key": key, "local_shape": list(local.shape), "got": got, "want": want})
    write(directory / f"rank-{rank}-weights-check.json", {"checked": checked, "mismatched": len(bad),
                                                          "first_mismatches": bad[:5], "reference": str(checksums)})
    torch.cuda.empty_cache()
    if bad:
        raise RuntimeError(f"loaded weights differ from the export checksums: {len(bad)} of {checked}")


def main():
    import torch
    import torch.distributed as dist
    from cosmos_framework.inference.common.init import init_script
    from cosmos_framework.inference.inference import OmniInference

    from .native import configure, future_actions, generate, inputs_for, setup

    init_script()
    configure()
    if not (dist.is_initialized() and dist.get_world_size() == 2):
        raise RuntimeError("the two-rank Cosmos 3 policy runs under torch.distributed.run with two ranks")
    rank = dist.get_rank()
    assert torch.cuda.current_device() == rank
    queue = Path(sys.argv[1])
    spec = json.loads((queue / "spec.json").read_text())
    started = time.monotonic()
    model = OmniInference.create(setup(spec, queue.parent / f"rank-{rank}", 2)).model
    model.eval()  # as the native RoboLab server does
    assert sum(module.training for module in model.modules()) == 0
    dtypes = sorted({str(p.dtype) for p in model.net.parameters()})
    assert dtypes == ["torch.bfloat16"], dtypes
    processor = inputs_for(spec)
    if spec.get("checksums"):
        verify_weights(model, spec["checksums"], rank, queue.parent)
    write(queue / f"rank-{rank}-loaded.json", {
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "rank": rank, "world_size": 2,
        "checkpoint": spec["checkpoint"], "parameter_dtypes": dtypes, "load_seconds": time.monotonic() - started,
        "max_allocated_bytes": torch.cuda.max_memory_allocated()})
    n = 0
    while True:
        payload = [None]
        if rank == 0:
            path = queue / f"request-{n:08d}.pkl"
            while not path.exists() and not (queue / "STOP").exists():
                time.sleep(.02)
            if (queue / "STOP").exists():
                payload[0] = {"stop": True}
            else:
                with path.open("rb") as stream:
                    payload[0] = pickle.load(stream)
        dist.broadcast_object_list(payload, src=0)
        value = payload[0]
        if value.get("stop"):
            break
        actions = future_actions(generate(model, processor(value["inputs"]), value["seed"]), spec["recipe"])
        torch.cuda.synchronize()
        if rank == 0:
            out = queue / f"response-{n:08d}.npy"
            temporary = out.with_suffix(".tmp")
            with temporary.open("xb") as stream:
                np.save(stream, actions, allow_pickle=False)
            temporary.replace(out)
        n += 1
    dist.destroy_process_group()
    write(queue / f"rank-{rank}-done.json", {"requests": n})


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        queue = Path(sys.argv[1])
        queue.mkdir(parents=True, exist_ok=True)
        write(queue / f"ERROR-rank-{os.environ.get('RANK')}.json",
              {"rank": os.environ.get("RANK"), "traceback": traceback.format_exc()})
        raise
