"""WorldAAKit public API.

Adapters: ``ModelAdapter``, ``AsyncModelAdapter``, ``BenchmarkAdapter``.
Data: ``Artifact``, ``ArtifactBundle``, ``Case``, ``Request``, ``Operation``,
``EvaluationResult``, ``Endpoint``, ``Port``, ``Option``, ``Protocol``. Execution: ``Runtime``,
``RunContext``, ``Model`` (the handle a benchmark drives in ``turns``/``rollout``),
``Excluded``, ``Deferred``, ``EvaluationRunner``. The protocols models and benchmarks share:
``worldaakit.protocols``; official evaluation harnesses: ``worldaakit.harness.HarnessBenchmark``;
HTTP APIs: ``worldaakit.api.http``.
"""

from .adapter import AsyncModelAdapter, BenchmarkAdapter, Deferred, Excluded, ModelAdapter
from .contracts import (
    Artifact,
    ArtifactBundle,
    Case,
    Endpoint,
    EvaluationResult,
    Operation,
    Port,
    Request,
)
from .runtime import Runtime
from .options import Option
from .protocols import Protocol
from .context import Model, RunContext


def __getattr__(name):
    # Importing an adapter in its runtime does not need the controller or registry.
    if name == "EvaluationRunner":
        from .runner import EvaluationRunner

        return EvaluationRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Artifact",
    "ArtifactBundle",
    "AsyncModelAdapter",
    "BenchmarkAdapter",
    "Case",
    "Deferred",
    "Endpoint",
    "EvaluationResult",
    "EvaluationRunner",
    "Excluded",
    "Model",
    "ModelAdapter",
    "Operation",
    "Option",
    "Port",
    "Request",
    "Protocol",
    "RunContext",
    "Runtime",
]

__version__ = "0.1.0"
