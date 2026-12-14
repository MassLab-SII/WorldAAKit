from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from ..adapter import AsyncModelAdapter, BenchmarkAdapter, Excluded, ModelAdapter
from ..contracts import (
    Artifact,
    ArtifactBundle,
    Case,
    EvaluationResult,
    Request,
)
from .execution import ExecutionContext, StagePayload
from ..io import stable_hash
from .cache import case_file_digests
from .planner import Binding


def _data(value: Any, *, expected_type: str, name: str) -> Any:
    artifacts = value if isinstance(value, tuple) else (value,)
    if len(artifacts) != 1:
        raise ValueError(f"{name} requires one artifact")
    artifact = artifacts[0]
    if artifact.type_id != expected_type or artifact.data is None:
        raise TypeError(f"{name} requires inline {expected_type}")
    return artifact.data


def _benchmark(context: ExecutionContext) -> BenchmarkAdapter:
    value = context.services.get("benchmark")
    if not isinstance(value, BenchmarkAdapter):
        raise TypeError("execution context requires a BenchmarkAdapter")
    return value


class BenchmarkCasesHandler:
    def run(self, stage, inputs, dependencies, context):
        del stage, inputs, dependencies
        benchmark = _benchmark(context)
        sources = case_file_digests(benchmark)
        cases = tuple(benchmark.cases(context.services.get("run")))
        if sources and case_file_digests(benchmark) != sources:
            raise ValueError("case source files changed while reading the dataset")
        ids = [case.id for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark returned duplicate case ids")
        for case in cases:
            if not isinstance(case, Case):
                raise TypeError("BenchmarkAdapter.cases must yield Case values")
            benchmark.validate_case(case)
        store = context.services.get("artifact_store")
        if store is not None:
            cases = tuple(store.ingest_case(case) for case in cases)
        return StagePayload(
            outputs={
                "cases": Artifact(
                    "core.cases",
                    data=[case.to_dict() for case in cases],
                    mime_type="application/json",
                )
            },
            data={"case_count": len(cases), **({"case_files": sources} if sources else {})},
        )


class ModelPredictHandler:
    uses_model = True

    @staticmethod
    def _request_id(case_id, endpoint, parameters):
        return stable_hash([case_id, endpoint, parameters])[:24]

    def run(self, stage, inputs, dependencies, context):
        cases = tuple(
            Case.from_dict(item)
            for item in _data(
                inputs["cases"], expected_type="core.cases", name="model.predict.cases"
            )
        )
        model = context.services.get("model")
        endpoint = context.services.get("endpoint")
        binding = context.services.get("binding")
        if not isinstance(model, ModelAdapter) or endpoint is None:
            raise RuntimeError("model.predict requires model and endpoint services")
        if not isinstance(binding, Binding):
            raise RuntimeError("model.predict requires a Binding service")
        requests = []
        for case in cases:
            try:
                parameters = endpoint.resolve_parameters(
                    case.parameters,
                    {
                        **dict(context.services.get("parameters", {})),
                        **dict(stage.params.get("parameters", {})),
                    },
                )
            except ValueError as error:
                raise ValueError(f"case {case.id}: {error}") from error
            request = Request(
                id=self._request_id(case.id, endpoint.id, parameters),
                case_id=case.id,
                endpoint=endpoint.id,
                inputs={
                    model_name: case.inputs[benchmark_name]
                    for benchmark_name, model_name in binding.inputs.items()
                    if benchmark_name in case.inputs
                },
                outputs=tuple(dict.fromkeys(binding.outputs.values())),
                parameters=parameters,
            )
            model.validate_generation_request(request)
            requests.append(request)

        start_model = context.services.get("start_model")
        if isinstance(model, AsyncModelAdapter):
            from .predictions import async_predictions

            bundles = async_predictions(context, stage, model, requests)
        else:
            from .predictions import completed_predictions
            from .invocation import invoke_model

            def predict(selected):
                if start_model is not None:
                    start_model()
                return invoke_model(context.services["run"], model, selected)
            bundles = completed_predictions(context, stage, dependencies, model, requests, predict)
        predictions, exclusions = [], []
        for request, bundle in zip(requests, bundles, strict=True):
            if isinstance(bundle, Excluded):
                if not bundle.allow_scoring:
                    raise ValueError(f"{request.case_id}: unapproved generation exclusion")
                exclusions.append({"case_id": request.case_id, "request_id": request.id, **asdict(bundle)})
                continue
            endpoint.validate_bundle(request, bundle)
            # On resume, keep the ID and parameters of the call that generated the answer.
            parameters = dict(bundle.provenance.get("parameters", request.parameters))
            rebound = ArtifactBundle(
                request_id=self._request_id(request.case_id, request.endpoint, parameters),
                case_id=bundle.case_id,
                outputs={
                    benchmark_name: bundle.outputs[model_name]
                    for benchmark_name, model_name in binding.outputs.items()
                    if model_name in bundle.outputs
                },
                status=bundle.status,
                error=bundle.error,
                timings=bundle.timings,
                usage=bundle.usage,
                provenance={
                    **dict(bundle.provenance),
                    "endpoint": endpoint.id,
                    "protocol": binding.protocol,
                    "output_binding": dict(binding.outputs),
                    "parameters": parameters,
                },
            )
            store = context.services.get("artifact_store")
            _benchmark(context).validate_prediction(rebound)
            predictions.append(store.ingest_bundle(rebound) if store else rebound)
        return StagePayload(
            outputs={
                "predictions": Artifact(
                    "core.bundles",
                    data=[item.to_dict() for item in predictions],
                    mime_type="application/json",
                    metadata={"exclusions": exclusions} if exclusions else {},
                )
            },
            data={"prediction_count": len(predictions), "excluded_count": len(exclusions)},
        )


class BenchmarkRolloutHandler:
    uses_model = True

    def run(self, stage, inputs, dependencies, context):
        from .rollout import run_rollouts

        cases = tuple(Case.from_dict(row) for row in _data(
            inputs["cases"], expected_type="core.cases", name="rollout.cases"))
        services = context.services
        previous = []
        if context.resume and context.history is not None:
            previous = [root / "rollouts" / _benchmark(context).id
                        for root in context.history.previous]
        bundles = run_rollouts(services["run"], _benchmark(context), services["model"],
            cases, services["endpoint"], services["binding"], services.get("parameters", {}),
            previous=previous, configuration=context.fingerprints.get(stage.id, ""))
        store = services.get("artifact_store")
        if store:
            bundles = tuple(store.ingest_bundle(bundle) for bundle in bundles)
        return StagePayload(outputs={"predictions": Artifact(
            "core.bundles", data=[bundle.to_dict() for bundle in bundles])},
            data={"episode_count": len(bundles)})


class BenchmarkEvaluateHandler:
    def run(self, stage, inputs, dependencies, context):
        del stage, dependencies
        benchmark = _benchmark(context)
        cases = tuple(
            Case.from_dict(item)
            for item in _data(
                inputs["cases"],
                expected_type="core.cases",
                name="benchmark.evaluate.cases",
            )
        )
        predictions = tuple(
            ArtifactBundle.from_dict(item)
            for item in _data(
                inputs["predictions"],
                expected_type="core.bundles",
                name="benchmark.evaluate.predictions",
            )
        )
        from .predictions import scoring_inputs
        from ..api.driver import GenerationRejected

        exclusions = []
        for row in inputs["predictions"].metadata.get("exclusions", ()):
            value = Excluded(**{key: row[key] for key in ("code", "message", "permanent", "allow_scoring")})
            if not value.allow_scoring or not value.code or not value.message or not row.get("request_id"):
                raise ValueError("invalid generation exclusion")
            failure = (GenerationRejected(value.message, code=value.code) if value.permanent
                       else TimeoutError(value.message) if value.code == "timeout" else value.message)
            # Classification needs only the model class and its configured options.
            approved = context.services["model_type"].classify(
                failure, options=context.services["model_options"])
            if not isinstance(approved, Excluded) or approved != value:
                raise ValueError("generation exclusion no longer matches the model policy")
            exclusions.append({"case_id": row["case_id"], "category": (
                "content_rejection" if value.permanent else "timeout" if value.code == "timeout" else "policy"
            ), "error_code": value.code, "reason": value.message})
        cases, predictions, coverage = scoring_inputs(benchmark, cases, predictions, exclusions)
        for bundle in predictions:
            benchmark.validate_prediction(bundle)
        run = context.services["run"]
        with benchmark.evaluation_session(run):
            result = EvaluationResult.from_value(benchmark.evaluate(cases, predictions, run))
        result = replace(result, metadata={**result.metadata, **benchmark.evaluation_metadata(), "generation_coverage": coverage})
        return StagePayload(
            outputs={
                "result": Artifact(
                    "core.metrics", data=result.to_dict(), mime_type="application/json"
                )
            },
            data={"metrics": dict(result.metrics)},
        )


def builtin_handlers() -> dict[str, Any]:
    return {
        "benchmark.cases": BenchmarkCasesHandler,
        "model.predict": ModelPredictHandler,
        "benchmark.rollout": BenchmarkRolloutHandler,
        "benchmark.evaluate": BenchmarkEvaluateHandler,
    }


__all__ = ["builtin_handlers"]
