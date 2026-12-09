"""Small native programs used to test actual process boundaries without GPU dependencies."""

import json
from pathlib import Path


def fail_with_deferred_cleanup(payload, context):
    def cleanup():
        result = json.loads((context.work_dir / "result.json").read_text())
        Path(payload["marker"]).write_text(result["status"])
    context.after_commit(cleanup)
    raise RuntimeError("fixture failed before native shutdown")


def task(payload, context):
    """A native client: asks the lane's policy (when it is served) for 3 * scale through the
    channel, one episode per seed."""
    import os
    import time

    from worldaakit.api.channel import connect

    if payload.get("policy"):
        with connect(payload["policy"]) as policy:
            observed = policy.invoke({"value": 3})["value"]
    else:
        observed = 6
    time.sleep(0.1)
    result = {
        "task": payload["task"],
        "episodes": [{"seed": seed, "success": observed == 6} for seed in payload["seeds"]],
        "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "run_dir": str(context.run_dir),
    }
    path = Path(payload["output"])
    path.write_text(json.dumps(result))
    return str(path)
