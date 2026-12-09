"""Validated, atomic completion records shared by local and isolated calls."""

from pathlib import Path
from dataclasses import asdict, replace

from ..contracts import ArtifactBundle
from .cache import check_artifacts, completion_files, request_identity, seal_artifacts
from ..io import read_json, stable_hash, write_json
from .runtime import RuntimeCancelled


def async_predictions(context, stage, model, requests):
    """Run APIs with durable per-request outcomes and the shared submission driver."""
    from ..adapter import Deferred, Excluded
    from ..api.driver import (
        GenerationPending, GenerationRejected, SubmissionPolicy, error_message,
        operation_scope, run_async,
    )

    run = context.services["run"]
    scope = operation_scope(model)
    reuse = context.resume and stage.cache.enabled
    directory = (run.state_dir(f"operations/{scope}") if reuse
                 else context.run_dir / ".operations" / scope)
    outcomes = run.state_dir(f"operations/{scope}/outcomes")
    sample_cache = run.state_dir("samples/" + stable_hash([
        model.id, run.benchmark_spec.id, context.services["endpoint"].id,
        run.run_dir.name if run.run_dir.parent.name == "cells" else None,
    ] + ([run.display_name] if getattr(run, "display_name", None) else [])))
    previous_receipts = ()
    policy = getattr(run, "submission_policy", None)
    if policy is None:
        policy = SubmissionPolicy(
            model.options.get("submit_interval_seconds", 0), model.options.get("max_new_tasks"),
        )
    results, pending, errors = {}, [], []
    keys = {request.id: request_identity(request) for request in requests}

    def path(request):
        return outcomes / f"{keys[request.id]}.json"

    def sample_path(request):
        return sample_cache / f"{stable_hash(request.case_id)}.json"

    def report():
        run.report_progress(len(results), len(requests), source="inference", unit="samples")

    def save(request, bundle):
        bundle = model._bundle(request, bundle)
        row = bundle.to_dict()
        row["provenance"].setdefault("parameters", dict(request.parameters))
        check_artifacts(row, allow_remote=True)
        seal_artifacts(row)
        write_json(path(request), {"request": keys[request.id], "bundle": row})
        write_json(sample_path(request), row)
        results[request.id] = ArtifactBundle.from_dict(row)
        report()
        return results[request.id]

    def fail(worker, request, error):
        outcome = worker.classify(error, options=worker.options)
        message = error_message(error, worker.options)
        if outcome is None:
            policy.stop_new()
        errors.append({"case_id": request.case_id, "request_id": request.id,
                       "error": message, "fatal": outcome is None})
        write_json(context.run_dir / "evidence" / "inference-errors.json", errors)
        if isinstance(outcome, Excluded):
            outcome = Excluded(outcome.code, message, outcome.permanent, outcome.allow_scoring)
            write_json(path(request), {"request": keys[request.id], "excluded": asdict(outcome)})
            results[request.id] = outcome
            report()
        return outcome or Deferred(message)

    for request in requests:
        if reuse:
            candidates = [sample_path(request), *(prior / "outcomes" / path(request).name
                                                   for prior, _ in previous_receipts)]
            for candidate in candidates:
                try:
                    record = read_json(candidate)
                    row = record.get("bundle", record)
                    bundle = replace(ArtifactBundle.from_dict(row), request_id=request.id)
                    model.spec().endpoint(request.endpoint).validate_bundle(request, bundle)
                    check_artifacts(row)
                    if bundle.successful:
                        results[request.id] = bundle
                        break
                except (OSError, ValueError, TypeError, KeyError):
                    continue
            if request.id in results:
                continue
        try:
            saved = read_json(path(request))
            if saved.get("request") != keys[request.id]:
                raise ValueError("saved prediction request differs")
            if "excluded" in saved:
                previous = Excluded(**saved["excluded"])
                if not previous.permanent and not reuse:
                    pending.append(request)
                    continue
                failure = (GenerationRejected(previous.message, code=previous.code)
                           if previous.permanent else TimeoutError(previous.message))
                outcome = model.classify(failure, options=model.options)
                if (isinstance(outcome, Excluded) and outcome.code == previous.code
                        and outcome.permanent == previous.permanent):
                    results[request.id] = outcome
                    continue
            elif reuse:
                bundle = ArtifactBundle.from_dict(saved["bundle"])
                model.spec().endpoint(request.endpoint).validate_bundle(request, bundle)
                check_artifacts(saved["bundle"])
                if bundle.status in {"completed", "cached"}:
                    write_json(sample_path(request), saved["bundle"])
                    results[request.id] = bundle
                    continue
        except (OSError, ValueError, TypeError, KeyError):
            pass
        pending.append(request)
    report()
    run_async(
        model, pending, run, directory=directory, policy=policy,
        concurrency=model.options.get("concurrency", 1),
        max_polls=model.options.get("max_polls", 1000),
        poll_interval_seconds=stage.params.get("poll_interval_seconds", 0.1),
        on_result=save, on_error=fail, previous_receipts=previous_receipts,
    )
    fatal = next((item for item in errors if item["fatal"]), None)
    if fatal:
        raise RuntimeError(f"{fatal['case_id']}: {fatal['error']}")
    if len(results) != len(requests) or any(
        isinstance(value, Excluded) and not value.allow_scoring for value in results.values()
    ):
        raise GenerationPending("Inference incomplete; saved predictions and accepted tasks remain resumable")
    return tuple(results[request.id] for request in requests)


def scoring_inputs(benchmark, cases, predictions, exclusions):
    """Validate cohort coverage once, then apply benchmark-owned group exclusions."""
    expected = {case.id for case in cases}
    by_case = {prediction.case_id: prediction for prediction in predictions}
    excluded_ids = {item["case_id"] for item in exclusions}
    if (len(expected) != len(cases) or len(by_case) != len(predictions)
            or len(excluded_ids) != len(exclusions) or excluded_ids & by_case.keys()
            or expected != excluded_ids | by_case.keys()):
        raise ValueError("prediction coverage mismatch: each case requires one prediction or explicit exclusion")
    unscored = benchmark.scoring_exclusions(cases, excluded_ids)
    if not set(unscored) <= by_case.keys() or any(
        not isinstance(reason, str) or not reason for reason in unscored.values()
    ):
        raise ValueError(f"{benchmark.id}: invalid scoring exclusions")
    selected = tuple(case for case in cases if case.id in by_case and case.id not in unscored)
    if not selected:
        raise ValueError(f"{benchmark.id}: no scoreable samples remain after group exclusions")
    excluded = [*exclusions, *(
        {"case_id": case.id, "category": "incomplete_group",
         "error_code": "incomplete_scoring_group", "reason": unscored[case.id]}
        for case in cases if case.id in unscored
    )]
    rejected = sum(item["category"] == "content_rejection" for item in exclusions)
    skipped = len(exclusions) - rejected
    timeout_count = sum(item["error_code"] == "timeout" for item in exclusions)
    coverage = {
        "selected_cases": len(cases), "scored_cases": len(selected),
        "rejected_cases": rejected, "skipped_cases": skipped, "unscored_cases": len(unscored),
        "generation_coverage": len(selected) / len(cases), "full_sample_coverage": not excluded,
        "excluded_samples": excluded,
        "note": (f"Moderation rejected {rejected}, generation timed out {timeout_count}, "
                 f"policy skipped {skipped}, incomplete scoring groups {len(unscored)}. "
                 f"Scores are computed over the remaining {len(selected)}/{len(cases)} completed samples."
                 if excluded else "All selected samples completed generation and were scored."),
    }
    return selected, tuple(by_case[case.id] for case in selected), coverage


class PredictionRecorder:
    def __init__(self, model, requests, *, path=None, call_id=None, completed_dir=None):
        self.model = model
        self.requests = {(item.case_id, item.id): item for item in requests}
        if len(self.requests) != len(requests):
            raise ValueError("prediction requests must have unique case/request IDs")
        self.path, self.call_id = path, call_id
        self.completed_dir = completed_dir
        self.rows = {}
        self.errors = []

    def persist(self):
        if self.path is not None:
            write_json(self.path, {"protocol": 1, "call_id": self.call_id,
                                   "predictions": list(self.rows.values()), "errors": self.errors})

    def record(self, request, result):
        key = (request.case_id, request.id)
        if key not in self.requests or self.requests[key] != request:
            raise ValueError("record_prediction received an unexpected request")
        bundle = self.model._bundle(request, result)
        if bundle.status not in {"completed", "cached"}:
            raise ValueError(f"prediction {request.id}: {bundle.status}: {bundle.error}")
        row = bundle.to_dict()
        check_artifacts(row, allow_remote=True)
        seal_artifacts(row)
        if key in self.rows and self.rows[key] != row:
            raise ValueError("conflicting duplicate prediction")
        self.rows[key] = row
        if self.completed_dir is not None:
            identity = stable_hash(request.case_id)
            write_json(self.completed_dir / f"{identity}.json",
                       {"protocol": 1, "call_id": self.call_id, "identity": identity,
                        "request": request.to_dict(), "bundle": row})
        self.persist()
        return bundle

    def results(self):
        return tuple(ArtifactBundle.from_dict(self.rows[key])
                     for key in self.requests if key in self.rows)


def predict_batch(context, model, requests, *, fail_fast=False, path=None, call_id=None):
    from ..adapter import ModelAdapter
    from .invocation import InvocationError

    requests = tuple(requests)
    completed_dir = (Path(context.run_dir) / "model" / model.id / "completed"
                     if getattr(context, "run_dir", None) is not None and getattr(context, "rank", 0) == 0 else None)
    recorder = PredictionRecorder(model, requests, path=path, call_id=call_id, completed_dir=completed_dir)
    context._prediction_recorder = recorder
    errors = []
    try:
        if type(model).predict_many is ModelAdapter.predict_many:
            for index, request in enumerate(requests):
                try:
                    recorder.record(request, model.invoke(request))
                except RuntimeCancelled:
                    raise
                except Exception as error:
                    recorder.errors.append({"case_id": request.case_id, "request_id": request.id,
                                            "error": f"{type(error).__name__}: {error}"})
                    recorder.persist()
                    errors.append(error)
                    if fail_fast:
                        break
                if hasattr(context, "report_progress"):
                    context.report_progress(index + 1, len(requests), unit="samples")
        else:
            try:
                bundles = tuple(model.invoke_many(requests))
                keys = [(bundle.case_id, bundle.request_id) for bundle in bundles]
                if len(set(keys)) != len(keys) or set(keys) - set(recorder.requests):
                    raise ValueError("unexpected or duplicate request ID")
                for key, bundle in zip(keys, bundles, strict=True):
                    recorder.record(recorder.requests[key], bundle)
                if set(keys) != set(recorder.requests):
                    raise ValueError("prediction coverage mismatch")
            except RuntimeCancelled:
                raise
            except Exception as error:
                for bundle in getattr(error, "predictions", ()):
                    key = (bundle.case_id, bundle.request_id)
                    if key not in recorder.requests:
                        raise ValueError("unexpected partial prediction") from error
                    recorder.record(recorder.requests[key], bundle)
                errors.append(error)
        if errors:
            raise InvocationError("; ".join(str(error) for error in errors),
                                  predictions=recorder.results()) from errors[0]
        return recorder.results()
    finally:
        context.partial_predictions = [bundle.to_dict() for bundle in recorder.results()]
        context._prediction_recorder = None


def record_prediction(context, request, result):
    recorder = getattr(context, "_prediction_recorder", None)
    if recorder is None:
        raise RuntimeError("record_prediction is only available during prediction")
    return recorder.record(request, result)


def completed_predictions(context, stage, dependencies, model, requests, invoke):
    """Fill only the missing cases of this experiment."""
    roots = []
    if context.resume and stage.cache.enabled:
        relative = Path("model") / model.id / "completed"
        roots.append(context.run_dir / relative)
        if context.history is not None:
            roots.extend(root / relative for root in context.history.previous)
    saved = {}
    available = completion_files(roots, wrapped=True)
    for index, request in enumerate(requests):
        for path in available.get(request.case_id, ()):
            try:
                record = read_json(path)
                if record.get("protocol") != 1:
                    continue
                original = ArtifactBundle.from_dict(record["bundle"])
                bundle = replace(original, request_id=request.id, provenance={
                    **original.provenance, "parameters": record["request"]["parameters"]})
                model.spec().endpoint(request.endpoint).validate_bundle(request, bundle)
                if bundle.status not in {"completed", "cached"}:
                    continue
                check_artifacts(record["bundle"])
                saved[index] = bundle
                break
            except (OSError, ValueError, TypeError, KeyError):
                continue
    missing = [index for index in range(len(requests)) if index not in saved]
    if missing:
        values = invoke(tuple(requests[index] for index in missing))
        saved.update(zip(missing, values, strict=True))
    return tuple(saved[index] for index in range(len(requests)))
