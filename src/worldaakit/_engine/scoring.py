"""Run an adapter operation in its own worker group and resume completed requests."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading

from ..contracts import ArtifactBundle, Request, normalize_artifacts
from .cache import check_artifacts, identity_options, request_identity, seal_artifacts
from .invocation import execution_spec, gpu_ids
from .sessions import ModelSession
from ..interaction import each_parameters
from ..io import read_json, stable_hash, write_json


class ScoringSession:
    def __init__(self, name, backend, operation, outputs, parameters, *, context):
        self.name, self.model = name, backend
        self.context = context.child(context.work_dir / "scorers" / name)
        self.endpoint = backend.spec().endpoint(operation)
        backend.bound_protocol = self.context.protocol = self.endpoint.protocol
        self.context.endpoint = self.endpoint
        self.outputs = outputs
        self.parameters = parameters
        self.identity = self.describe(backend, operation, parameters)
        self.records = context.state_dir("scorers/" + stable_hash(self.identity)[:16])
        self._lock = threading.Lock()
        self._sessions = self._pool = None

    @staticmethod
    def describe(backend, operation, parameters):
        return {
            "model": backend.id,
            "endpoint": operation,
            "options": identity_options(backend, backend.options),
            "parameters": parameters,
        }

    def request(self, inputs, parameters=None):
        values = normalize_artifacts(inputs, self.endpoint.inputs, owner=self.name)
        params = self.endpoint.resolve_parameters(parameters, self.parameters)
        request = Request(
            case_id=self.name,
            endpoint=self.endpoint.id,
            inputs=values,
            outputs=self.outputs,
            parameters=params,
        )
        return replace(request, id=request_identity(request)[:24])

    def invoke(self, inputs, *, parameters=None):
        return self.invoke_many((inputs,), parameters=parameters)[0]

    def invoke_many(self, batch, *, parameters=None):
        requests = tuple(
            self.request(inputs, params)
            for inputs, params in zip(batch, each_parameters(parameters, len(batch)), strict=True)
        )
        return self._answer(requests)

    def _answer(self, requests: tuple[Request, ...]) -> tuple[ArtifactBundle, ...]:
        answers: dict[str, ArtifactBundle] = {}
        pending: dict[str, Request] = {}
        for request in requests:
            if request.id in answers or request.id in pending:
                continue
            recorded = self._recorded(request)
            if recorded is not None:
                answers[request.id] = recorded
            else:
                pending[request.id] = request

        def record(request, bundle):
            if request.id not in answers:
                self.endpoint.validate_bundle(request, bundle)
                if bundle.status not in {"completed", "cached"}:
                    raise RuntimeError(f"{self.name} request {bundle.status}: {bundle.error}")
                row = bundle.to_dict()
                check_artifacts(row, allow_remote=True)
                seal_artifacts(row)
                write_json(self.records / f"{request.id}.json", row)
                answers[request.id] = ArtifactBundle.from_dict(row)
            return answers[request.id]

        if pending:
            self._progress(len(answers), len(answers) + len(pending))
            for request, bundle in zip(
                pending.values(), self._run(tuple(pending.values()), record), strict=True
            ):
                record(request, bundle)
            self._progress(len(answers), len(answers))
        return tuple(answers[request.id] for request in requests)

    def _recorded(self, request: Request) -> ArtifactBundle | None:
        if not getattr(self.context, "reuse_results", True):
            return None
        try:
            row = read_json(self.records / f"{request.id}.json")
            check_artifacts(row, allow_remote=True)
            bundle = ArtifactBundle.from_dict(row)
            if bundle.request_id != request.id:
                raise ValueError("inference record identity mismatch")
            self.endpoint.validate_bundle(request, bundle)
        except (OSError, TypeError, ValueError, KeyError):
            return None
        return bundle

    def _progress(self, completed: int, total: int) -> None:
        report = getattr(self.context, "report_progress", None)
        if report is not None:
            report(
                completed,
                total,
                source=f"scorer:{self.name}",
                unit="requests",
                description=f"{type(self.model).id} as {self.name}",
            )

    def _run(self, requests: tuple[Request, ...], record) -> tuple[ArtifactBundle, ...]:
        model = self.model
        sessions = self._start()
        if sessions[0] is model:  # in this process; adapters are not promised to be thread-safe
            with self._lock:
                self.context.record_prediction = record
                try:
                    return tuple(model.invoke_many(requests))
                finally:
                    del self.context.record_prediction
        batches = [requests[index : index + 16] for index in range(0, len(requests), 16)]

        def run(batch):
            session = self._pool.get()
            try:
                return session.predict_many(batch)
            finally:
                self._pool.put(session)

        with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
            return tuple(bundle for group in pool.map(run, batches) for bundle in group)

    def _start(self) -> list:
        """The model, or its worker sessions (one per GPU replica group), started on first use."""
        import queue

        with self._lock:
            if self._sessions is not None:
                return self._sessions
            model = self.model
            spec = execution_spec(model, "predict")
            if spec is None:
                model.start(self.context)
                self._sessions = [model]
                return self._sessions
            groups: tuple = (None,)
            if spec.gpus is not None:
                devices = gpu_ids(spec.gpus)
                size = spec.gpus_per_replica if spec.shard else len(devices)
                if len(devices) % size:
                    raise ValueError(f"scorer[{self.name}]: gpus must form complete replica groups")
                groups = tuple(
                    ",".join(devices[index : index + size]) for index in range(0, len(devices), size)
                )
            sessions = []
            for group in groups:
                session = ModelSession(model, self.context, endpoint=self.endpoint, binding=None)
                if group is not None:
                    session.spec = replace(spec, gpus=group)
                sessions.append(session)
            self._pool = queue.Queue()
            for session in sessions:
                self._pool.put(session)
            self._sessions = sessions
            return sessions

    def close(self) -> None:
        with self._lock:
            sessions, self._sessions, self._pool = self._sessions, None, None
        if not sessions:
            return
        if sessions[0] is self.model:
            self.model.close()
            return
        errors = []
        for session in sessions:
            try:
                session.close()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]
