"""CPU torchrun collectives, nested calls, and failed-peer cleanup."""

import importlib.util
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from worldaakit._engine.invocation import call

pytestmark = pytest.mark.integration


def echo(payload):
    assert "worldaakit.models.mock" not in sys.modules, "worker scanned registry"
    return {"pid": os.getpid(), "payload": payload}


def distributed_sum(payload, context):
    import torch
    import torch.distributed as dist

    Path(payload["pids"]).joinpath(f"{context.rank}.pid").write_text(str(os.getpid()))
    dist.init_process_group("gloo", timeout=timedelta(seconds=10))
    if context.rank == 1:
        if payload.get("fail"):
            raise RuntimeError("deliberate rank failure")
        nested = context.call(f"{__name__}:echo", {"nested": True})
        assert nested["payload"] == {"nested": True}
    value = torch.tensor([context.rank + 1])
    dist.all_reduce(value)
    result = {"sum": value.item(), "world_size": context.world_size}
    dist.destroy_process_group()
    return result


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is required for CPU torchrun")
def test_two_rank_cpu_collective_and_failed_peer_cleanup(tmp_path):
    from isolation_fixture import ProcessContext

    context = ProcessContext(tmp_path)
    for fails in (False, True):
        pids = tmp_path / f"ranks-{fails}"
        pids.mkdir()

        def launch():
            return call(
                context, distributed_sum, {"pids": str(pids), "fail": fails},
                with_context=True, launcher="torchrun", nproc_per_node=2,
                timeout_seconds=25, environment={"OMP_NUM_THREADS": "1"},
            )

        if fails:
            started = time.monotonic()
            with pytest.raises(RuntimeError):
                launch()
            assert time.monotonic() - started < 20
        else:
            assert launch() == {"sum": 3, "world_size": 2}
        paths = list(pids.glob("*.pid"))
        assert len(paths) == 2
        for path in paths:
            with pytest.raises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)
