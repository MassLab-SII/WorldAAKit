"""Durable asynchronous calls; adapters own provider details, callers own outcomes."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import threading
import time

from ..contracts import ArtifactBundle, Operation
from .._engine.cache import check_artifacts, identity_options, request_identity, seal_artifacts
from ..io import read_json, stable_hash, write_json
from ..paths import active_roots
from .._engine.runtime import RuntimeCancelled


class SubmissionStopped(RuntimeError):
    """No new paid task was submitted; existing receipts remain resumable."""


class GenerationPending(RuntimeError):
    """An unresolved sample needs a later run, without authorizing a new POST."""


class SubmissionOutcomeUnknown(RuntimeError):
    """A saved submission intent has no task ID and requires explicit retry policy."""


class GenerationRejected(RuntimeError):
    """A definite per-request rejection, never a transport or authentication error."""

    def __init__(self, message, *, code):
        self.code = code
        super().__init__(message)


class SubmissionPolicy:
    """One submission budget and POST throttle shared across API workers."""

    def __init__(self, interval_seconds=5, max_new_tasks=None):
        if (isinstance(interval_seconds, bool)
                or not math.isfinite(float(interval_seconds)) or float(interval_seconds) < 0):
            raise ValueError("submit_interval_seconds must be finite and >= 0")
        if max_new_tasks is not None and (
            isinstance(max_new_tasks, bool) or not str(max_new_tasks).isdigit()
        ):
            raise ValueError("max_new_tasks must be an integer >= 0")
        self.interval = float(interval_seconds)
        self.maximum = None if max_new_tasks is None else int(max_new_tasks)
        self.created = 0
        self._next_post = 0.0
        self._lock = threading.Lock()
        self._submitted_requests = set()
        self._stopped = threading.Event()
        self.cancelled = threading.Event()

    def authorize(self, request_key=None):
        with self._lock:
            if self._stopped.is_set() or self.cancelled.is_set():
                raise SubmissionStopped("New submissions stopped after an error or cancellation")
            if self.maximum is not None and self.created >= self.maximum:
                raise SubmissionStopped(f"Reached max_new_tasks={self.maximum}; rerun to resume")
            if request_key is not None and request_key in self._submitted_requests:
                raise SubmissionStopped("Sample already submitted in this run; rerun to retry")
            self.created += 1
            if request_key is not None:
                self._submitted_requests.add(request_key)

    def stop_new(self):
        # Do not wait behind a worker's throttle sleep before closing the circuit.
        self._stopped.set()

    def delay(self, seconds):
        if self.cancelled.wait(max(0, seconds)):
            raise SubmissionStopped("Inference cancelled; accepted tasks can be resumed")

    def before_post(self):
        with self._lock:
            self.delay(self._next_post - time.monotonic())
            if self._stopped.is_set():
                raise SubmissionStopped("New submissions stopped after an error")
            self._next_post = time.monotonic() + self.interval


def error_message(error, options):
    """Redact the configured environment secret before persisting an API error."""
    secret = os.environ.get(str(options.get("api_key_env", "")), "").strip()
    message = str(error)
    return message.replace(secret, "[REDACTED]") if secret else message


def operation_scope(model):
    """Execution and retry policies do not change the durable receipt identity."""
    policies = {
        "retry_failed_samples", "retry_unknown_submissions", "skip_timeouts",
        "continue_on_submission_timeout", "request_timeout_seconds", "poll_timeout_seconds",
        "retry_interval_seconds", "max_retries",
    }
    options = {key: value for key, value in identity_options(model, model.options).items()
               if key not in policies}
    return stable_hash([model.id, options])


@contextmanager
def _receipt_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GenerationPending(f"Another inference owns receipt {path}; rerun to resume") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _bundle(model, request, value, *, cached=False):
    bundle = model._bundle(request, value)
    if bundle.status not in {"completed", "cached"}:
        raise ValueError(f"prediction {request.id}: {bundle.status}: {bundle.error}")
    row = bundle.to_dict()
    check_artifacts(row, allow_remote=not cached)
    seal_artifacts(row)
    if cached and row != bundle.to_dict():
        raise ValueError("collected artifacts have missing or inconsistent checksums")
    return ArtifactBundle.from_dict(row)


def predict_async(model, request, *, directory, policy, max_polls=1000,
                  poll_interval_seconds=0.1, previous_receipts=()):
    """Submit or recover one call, persisting intent before any generic POST.

    ``directory`` belongs to one persistent model/configuration identity. An
    adapter managing its own receipts (such as Seedance) remains their sole owner.
    Failed or unknown submissions require explicit retry options. A shared policy
    permits at most one new submission per request per run; corrupt media is recollected.
    """
    if type(max_polls) is not int or max_polls < 0:
        raise ValueError("max_polls must be an integer >= 0")
    if (isinstance(poll_interval_seconds, bool)
            or not math.isfinite(float(poll_interval_seconds)) or float(poll_interval_seconds) < 0):
        raise ValueError("poll_interval_seconds must be finite and >= 0")
    model.spec().endpoint(request.endpoint).validate_request(request)
    model.submission_policy = policy

    def collect(operation, save=None):
        polls = 0
        while operation.state not in {"completed", "succeeded", "failed", "cancelled"}:
            if policy.cancelled.is_set():
                raise SubmissionStopped("Inference cancelled; rerun to resume")
            if polls >= max_polls:
                raise TimeoutError(f"Operation {operation.id}: polling limit reached; rerun to resume")
            operation = model.poll(operation)
            if save is not None:
                save(operation)
            polls += 1
            if operation.state not in {"completed", "succeeded", "failed", "cancelled"} and save is not None:
                policy.delay(float(poll_interval_seconds))
        bundle = _bundle(model, request, model.collect(operation))
        if save is not None:
            save(operation, bundle)
        return bundle

    fingerprint = request_identity(request)
    path = Path(directory) / f"{stable_hash([request.case_id, request.id, fingerprint])}.json"
    if not path.exists():
        for previous in previous_receipts:
            candidate = Path(previous) / path.name
            if candidate.is_file():
                path = candidate
                break
    if model.manages_submission_policy:
        # Only the lock is ours: the adapter remains the sole operation writer.
        with _receipt_lock(path):
            return collect(model.submit(request))

    identity = {"model": model.id, "request": fingerprint}
    with _receipt_lock(path):
        base = {"protocol": 1, "identity": identity,
                "case_id": request.case_id, "request_id": request.id}

        def save(operation, bundle=None):
            write_json(path, {**base, "operation": operation.to_dict(),
                              **({"bundle": bundle.to_dict()} if bundle is not None else {})})

        saved = read_json(path) if path.is_file() else None
        resubmit = False
        if saved is not None:
            if saved.get("protocol") != 1 or saved.get("identity") != identity:
                raise ValueError(f"Receipt identity differs from the current request: {path}")
            if "rejection" in saved:
                raise GenerationRejected(saved["rejection"]["message"], code=saved["rejection"]["code"])
            if not saved.get("operation"):
                if not model.options.get("retry_unknown_submissions", False):
                    raise SubmissionOutcomeUnknown(f"Submission outcome unknown; inspect provider and receipt: {path}")
                resubmit = True
            else:
                operation = Operation.from_dict(saved["operation"])
                resubmit = operation.state == "failed" and model.options.get("retry_failed_samples", False)
                if saved.get("bundle"):
                    resubmit = False
                    try:
                        return _bundle(model, request, ArtifactBundle.from_dict(saved["bundle"]), cached=True)
                    except (OSError, ValueError, TypeError, KeyError):
                        # Re-download using this accepted task, never create a new one.
                        pass
        if saved is None or resubmit:
            policy.authorize(str(path.resolve()))
            policy.before_post()
            if resubmit:
                archive = path.parent / "attempts" / path.stem / f"{time.time_ns()}.json"
                write_json(archive, saved)
            write_json(path, {**base, "submission_pending": True})
            try:
                operation = model.submit(request)
            except GenerationRejected as error:
                write_json(path, {**base, "rejection": {
                    "code": error.code, "message": error_message(error, model.options)}})
                raise
            save(operation)
        try:
            return collect(operation, save)
        except GenerationRejected as error:
            write_json(path, {**read_json(path), "rejection": {
                "code": error.code, "message": error_message(error, model.options)}})
            raise


def run_async(model, requests, context, *, directory, policy, concurrency=1,
              max_polls=1000, poll_interval_seconds=0.1, on_result, on_error, previous_receipts=()):
    """Run independent API workers; callbacks serialize durable outcome publication.

    Callbacks return caller-owned outcomes. A fatal callback closes new submissions,
    drains accepted tasks, then propagates its first error. Native synchronous
    batching does not pass through this function.
    """
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be an integer >= 1")
    requests = tuple(requests)
    keys = [(request.case_id, request.id) for request in requests]
    if len(keys) != len(set(keys)):
        raise ValueError("prediction requests must have unique case/request IDs")
    callback_lock = threading.Lock()
    failure_lock = threading.Lock()
    first_error = None

    def failed(error):
        nonlocal first_error
        policy.stop_new()
        with failure_lock:
            if first_error is None:
                first_error = error

    def generate(request):
        worker = None
        try:
            try:
                worker = type(model)(model.options)
                worker.bound_protocol = model.bound_protocol
                worker.submission_policy = policy
                worker.start(context)
                bundle = predict_async(worker, request, directory=directory, policy=policy,
                    max_polls=max_polls, poll_interval_seconds=poll_interval_seconds,
                    previous_receipts=previous_receipts)
            except RuntimeCancelled:
                policy.cancelled.set()
                raise
            except Exception as error:
                with callback_lock:
                    try:
                        return on_error(worker or model, request, error)
                    except BaseException as failure:
                        failed(failure)
                        raise
            with callback_lock:
                try:
                    return on_result(request, bundle)
                except BaseException as error:
                    failed(error)
                    raise
        finally:
            if worker is not None:
                try:
                    worker.close()
                except BaseException as error:
                    failed(error)
                    raise

    results = [None] * len(requests)
    # Each worker constructs its own adapter, including that adapter's bound data/weight paths.
    roots = getattr(model, "_path_roots", active_roots.get())
    pool = ThreadPoolExecutor(max_workers=concurrency, initializer=active_roots.set, initargs=(roots,))
    try:
        futures = {pool.submit(generate, request): index for index, request in enumerate(requests)}
        for future in as_completed(futures):
            try:
                results[futures[future]] = future.result()
            except RuntimeCancelled:
                policy.cancelled.set()
                raise
            except Exception as error:
                failed(error)
    except BaseException:
        policy.cancelled.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if first_error is not None:
        raise first_error
    return tuple(results)
