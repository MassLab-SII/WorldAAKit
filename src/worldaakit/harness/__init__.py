"""Mechanisms every official evaluation harness uses; names no model, benchmark or robot.

A benchmark that runs an official harness against a policy subclasses ``HarnessBenchmark``:
the harness process calls the lane's model through ``Model.serve()`` (``api.channel``), or
calls an external service itself (a service endpoint, ``Model.service``). Here live the shared
pieces: auditing native processes (``audit``), resumable episode stores and how a policy's
sampling state carries across episodes (``episodes``, ``recovery``) and progress counting
(``activity``).
"""


def __getattr__(name):
    # Lazy, so engine modules can import harness helpers without import cycles.
    if name == "HarnessBenchmark":
        from .benchmark import HarnessBenchmark

        return HarnessBenchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["HarnessBenchmark"]
