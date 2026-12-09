"""Benchmarks configure and own their private scorers."""

from contextlib import ExitStack, contextmanager
from functools import cached_property

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.options import Option
from worldaakit.runner import ScoringSession


class ScoredBenchmark(BenchmarkAdapter):
    # Each entry lists (backend class, local operation, outputs), in default-first order.
    scorers = {}

    @classmethod
    def option_schema(cls):
        return {
            **super().option_schema(),
            **{
                key: Option(
                    type=(dict, str), scope="evaluate", description="Private scoring backend and options"
                )
                for key in cls.scorers
            },
        }

    @cached_property
    def scoring_backends(self):
        selected = {}
        for name, choices in self.scorers.items():
            config = self.options.get(name) or {}
            if isinstance(config, str):
                config = {"model": config}
            backend_id = config.get("model", choices[0][0].id)
            backend, operation, outputs = next(
                (choice for choice in choices if choice[0].id == backend_id), (None, None, None)
            )
            if backend is None or config.get("endpoint", operation) != operation:
                raise ValueError(f"{self.id}.{name}: unsupported scoring backend {backend_id!r} or operation")
            unknown = config.keys() - {"model", "endpoint", "options", "parameters"}
            if unknown:
                raise ValueError(f"{self.id}.{name}: unknown scoring options {sorted(unknown)}")
            options = dict(config.get("options", {}))
            try:
                model = backend(options)
                params = config.get("parameters", {})
                model.spec().endpoint(operation).resolve_parameters(overrides=params, partial=True)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{self.id}.{name}: {error}") from error
            selected[name] = (model, operation, outputs, params)
        return selected

    def evaluation_resources(self):
        return tuple(model for model, *_ in self.scoring_backends.values())

    def evaluation_metadata(self):
        return {
            "scorers": {
                name: ScoringSession.describe(model, operation, parameters)
                for name, (model, operation, _, parameters) in self.scoring_backends.items()
            }
        }

    @contextmanager
    def evaluation_session(self, context):
        self.judges = {}
        with ExitStack() as stack:
            for name, args in self.scoring_backends.items():
                judge = ScoringSession(name, *args, context=context)
                self.judges[name] = judge
                stack.callback(judge.close)
            try:
                yield
            finally:
                self.judges = {}
