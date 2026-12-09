"""Persist a native RoboDojo batch boundary before recycling its simulator."""
import base64
import json
import os
from pathlib import Path
import random
import threading
import uuid

from worldaakit.harness.audit import checkpoint


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def rng_state(restore=None):
    import numpy as np
    import torch
    def tuples(value):
        return tuple(tuples(item) for item in value) if isinstance(value, list) else value
    def encode(value):
        return base64.b64encode(bytes(value.cpu().tolist())).decode("ascii")
    def decode(value):
        return torch.tensor(list(base64.b64decode(value, validate=True)), dtype=torch.uint8)
    if restore is not None:
        random.setstate(tuples(restore["python"]))
        data = restore["numpy"]
        np.random.set_state((data[0], np.asarray(data[1], dtype=np.uint32), *data[2:]))
        torch.set_rng_state(decode(restore["torch_cpu"]))
        if torch.cuda.device_count() != len(restore["torch_cuda"]):
            raise ValueError("simulator CUDA device count changed")
        torch.cuda.set_rng_state_all([decode(value) for value in restore["torch_cuda"]])
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch_cpu": encode(torch.get_rng_state()),
            "torch_cuda": [encode(value) for value in torch.cuda.get_rng_state_all()]}


class ManagedRoboDojo:
    def __init__(self, receipt):
        self.receipt = Path(receipt)

    def shutdown(self, close_client, close_simulator, timeout_seconds=30):
        # The GPU driver can deadlock in Isaac Sim shutdown after a broken scene.
        # Only a process with a sealed result and import record may take this path.
        if not self.receipt.is_file() or not self.receipt.with_name("boundary-imports.json").is_file():
            raise RuntimeError("cannot bound shutdown before sealing the native boundary")
        finished = threading.Event()
        def guard():
            if finished.wait(timeout_seconds):
                return
            atomic(self.receipt.with_name("shutdown.json"), {"status": "forced_after_seal", "timeout_seconds": timeout_seconds})
            os._exit(0)
        thread = threading.Thread(target=guard, daemon=True)
        thread.start()
        try:
            close_client()
            close_simulator()
        finally:
            finished.set()
            thread.join(timeout=1)

    def restore(self, env, resume):
        if not resume:
            return
        state = resume.get("worldaakit_boundary")
        if not state or state.get("schema") != 1:
            raise ValueError("managed RoboDojo cannot reuse an unsealed native resume file")
        seeds, index = state["seed_list"], state["seed_index"]
        if (len(seeds) != len(set(seeds)) or not 0 <= index <= len(seeds)
                or any(seed not in env.seed_manager.seed_info for seed in seeds)):
            raise ValueError("native layout queue changed")
        env.seed_manager.seed_list = seeds
        env.seed_manager.idx = index
        env.seed_manager.st_idx = 0
        env.seed_manager.ed_idx = len(seeds)
        env.seed_manager._current_batch_seeds = None
        env.unstable_nums = resume["unstable_nums"]
        rng_state(state["rng"])

    def next_seeds(self, env, resume, max_count):
        pending = resume.get("worldaakit_boundary", {}).get("pending_seeds") if resume else None
        if pending is not None:
            if len(pending) != env.num_envs or not any(seed is not None for seed in pending):
                raise ValueError("invalid native replacement batch")
            return pending
        return env.seed_manager.get_seeds(max_count=max_count)

    def boundary(self, env, complete, pending_seeds=None):
        env.persist_resume_manifest()
        path = Path(env.resume_manifest_path())
        resume = json.loads(path.read_text())
        resume["save_dir"] = str(Path(env.save_dir).resolve())
        resume["worldaakit_boundary"] = {"schema": 1, "seed_list": env.seed_manager.seed_list,
                                        "seed_index": env.seed_manager.idx, "rng": rng_state(),
                                        "pending_seeds": pending_seeds, "num_envs": env.num_envs}
        # A zero-valid-episode batch may still advance past native unstable layouts.
        result = dict(env.eval_result)
        result_path = Path(env.save_dir) / "_result.json"
        atomic(result_path, result)
        atomic(path, resume)
        # Raises unless the simulator runs under an audited entry (native import provenance).
        imports = checkpoint("managed_batch_boundary")
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        atomic(self.receipt.with_name("boundary-imports.json"), imports)
        atomic(self.receipt, {"schema": 1, "run_id": env.run_id, "complete": bool(complete),
                             "resume": resume, "result": result,
                             "result_path": str(result_path.resolve())})
