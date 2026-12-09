"""``worldaakit serve``: any registered model as a small HTTP service.

``POST /v1/jobs`` submits a request, deduplicated by content, and ``GET /v1/jobs/{id}``
reports it; files travel by SHA-256 through ``/v1/files/{sha256}``. Stateful endpoints
use ``POST /v1/reset`` and ``POST /v1/invoke``, and ``POST /v1/sampling_state`` snapshots or
restores the model's sampling state. Jobs are durable: a restarted server
answers finished jobs again and resumes unfinished ones. A client selects the service with
the model option ``endpoint_url`` (see ``api.remote``).
"""

from __future__ import annotations

from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import queue
import shutil
import threading
from typing import Any, Mapping
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from ..contracts import Plan, Request, Stage, is_sha256
from ..io import digest_file, read_json, slugify, stable_hash, write_json
from .http import LOOPBACK, api_key

PROTOCOL = 1


def map_files(value: Any, convert) -> Any:
    """Apply ``convert`` to every file artifact (a dict with type_id and uri) inside ``value``."""
    if isinstance(value, list):
        return [map_files(item, convert) for item in value]
    if isinstance(value, dict):
        if isinstance(value.get("type_id"), str) and value.get("uri"):
            return convert(value)
        return {key: map_files(item, convert) for key, item in value.items()}
    return value


def identity(model_type, options: Mapping[str, Any]) -> dict:
    from .._engine.cache import identity_options

    return {"id": model_type.id,
            "options": identity_options(model_type, options)}


class FileStore:
    """Content-addressed files; the original suffix is kept so tools can dispatch on it."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def find(self, sha: str) -> Path | None:
        if not is_sha256(sha):
            raise ValueError("file names are SHA-256 digests")
        return next((path for path in (self.root / sha[:2]).glob(sha + "*")
                     if not path.name.endswith(".part")), None)

    def put(self, sha: str, source, suffix: str = "") -> Path:
        existing = self.find(sha)
        if existing is not None:
            return existing
        if suffix and (not suffix.startswith(".") or not suffix[1:].isalnum() or len(suffix) > 16):
            raise ValueError("invalid file suffix")
        target = self.root / sha[:2] / (sha + suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{uuid4().hex}.part")
        try:
            if isinstance(source, (str, Path)):
                shutil.copyfile(source, partial)
            else:
                with partial.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if digest_file(partial) != sha:
                raise ValueError("uploaded file does not match its SHA-256")
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        return target


class ModelService:
    """One model instance, its prepared runtimes, and a durable job queue."""

    def __init__(self, model_id: str, options: Mapping[str, Any] | None = None, *,
                 output_dir: str | Path = "outputs", registry=None, batch_size: int = 8, protocol: str | None = None):
        from ..registry import default_registry
        from ..runner import EvaluationRunner, LocalContext

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.model_type = (registry or default_registry()).model(model_id)
        key = model_id.strip().lower()
        self.options = {**self.model_type.alias_options.get(key, {}), **(options or {})}
        EvaluationRunner._reject_secrets(self.options)
        offered = {e.protocol for e in self.model_type.spec().endpoints.values()}
        alias = self.model_type.aliases.get(key)
        if protocol and alias and protocol != alias:
            raise ValueError(f"{model_id} selects {alias}, incompatible with {protocol}")
        self.protocol = protocol or alias
        if self.protocol is None and len(offered) == 1:
            self.protocol = next(iter(offered))
        if self.protocol is not None:
            if self.protocol not in offered:
                raise ValueError(f"{model_id} offers {sorted(offered)}")
            self.model_type = self.model_type.implementation_for(self.protocol)
        elif any(self.model_type.implementation_for(name) is not self.model_type for name in offered):
            raise ValueError(f"{model_id}: select the served backend with --protocol from {sorted(offered)}")
        self.model = self.model_type(self.options)
        self.model.bound_protocol = self.protocol
        self.batch_size = batch_size
        self.identity = identity(self.model_type, self.options)
        scope = stable_hash(self.identity)[:16]
        if len(offered) > 1 and self.protocol:
            scope += "-" + slugify(self.protocol, 96)
        root = Path(output_dir).expanduser().resolve()
        self.context = LocalContext(root / f"serve-{slugify(model_id, 80)}-{scope}", history_root=root)
        self.context.protocol = self.protocol
        state = self.context.state_dir(f"serve/{scope}")
        self.files = FileStore(state / "files")
        self.jobs_dir = state / "jobs"
        self.jobs_dir.mkdir(exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()  # one model, one call at a time
        self.session: str | None = None
        self._stack = ExitStack()

    def info(self) -> dict:
        return {"protocol": PROTOCOL, "bound_protocol": self.protocol, "model": self.model_type.spec().to_dict(), "identity": self.identity}

    def start(self) -> None:
        """Prepare the model's runtimes, load it, and resume unfinished jobs."""
        from .._engine.invocation import execution_requirements, execution_runtimes, execution_spec
        from .._engine.runtime import managed_runtimes

        requirements = {**self.model.requirements_for_run(), **execution_requirements(self.model)}
        plan = Plan(id=f"serve-{self.model_type.id}",
                    stages=(Stage("predict", "model.predict", outputs={"predictions": "core.bundles"}),),
                    runtimes={"core": {}, **execution_runtimes(self.model)})
        self.context.run_dir.mkdir(parents=True, exist_ok=True)
        executors = self.context.prepare(plan, requirements, lock=self.context.run_dir / "setup.json")
        self._stack.enter_context(managed_runtimes(executors.values()))
        self.context._active_executors = executors
        if execution_spec(self.model, "predict") is None:
            self.model.start(self.context)
            self._stack.callback(self.model.close)
        for path in sorted(self.jobs_dir.glob("*.json")):
            job = read_json(path)
            self.jobs[job["id"]] = job
            if job["state"] in {"queued", "running"}:
                self.queue.put(job["id"])
        threading.Thread(target=self._work, name="worldaakit-serve", daemon=True).start()

    def close(self) -> None:
        self._stack.close()

    # Wire format: file artifacts carry ``uri: "sha256:<digest>"`` and a ``suffix``.
    def _local(self, wire: Mapping[str, Any]) -> Request:
        def resolve(artifact):
            sha = str(artifact["uri"]).removeprefix("sha256:")
            path = self.files.find(sha)
            if path is None:
                raise FileNotFoundError(f"upload {sha} before submitting the request")
            return {**{k: v for k, v in artifact.items() if k != "suffix"}, "uri": str(path), "sha256": sha}

        request = Request.from_dict(map_files(dict(wire), resolve))
        if self.protocol and self.model.spec().endpoint(request.endpoint).protocol != self.protocol:
            raise ValueError(f"service is bound to {self.protocol}")
        return request

    def _wire(self, bundle) -> dict:
        def publish(artifact):
            path = Path(artifact["uri"])
            sha = digest_file(path)
            self.files.put(sha, path, path.suffix.lower())
            return {**artifact, "uri": "sha256:" + sha, "sha256": sha, "size_bytes": path.stat().st_size,
                    "suffix": path.suffix.lower()}

        return map_files(bundle.to_dict(), publish)

    def _save(self, job: dict) -> dict:
        write_json(self.jobs_dir / f"{job['id']}.json", job)
        return job

    def submit(self, wire: Mapping[str, Any]) -> dict:
        request = self._local(wire)  # validates the uploads before accepting the job
        self.model.spec().endpoint(request.endpoint).validate_request(request)
        key = stable_hash(map_files(dict(wire), lambda a: {k: v for k, v in a.items() if k not in {
            "source", "size_bytes", "suffix"}}))
        with self.lock:
            job = self.jobs.get(key)
            if job is None or job["state"] == "failed":
                job = self.jobs[key] = self._save({"id": key, "state": "queued", "request": dict(wire)})
                self.queue.put(key)
        return self.status(key)

    def status(self, key: str) -> dict:
        job = self.jobs.get(key)
        if job is None:
            raise KeyError(key)
        return {k: v for k, v in job.items() if k != "request"}

    def _work(self) -> None:
        from .._engine.invocation import invoke_model

        while True:
            keys = [self.queue.get()]
            while len(keys) < self.batch_size:
                try:
                    keys.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            with self.lock:
                jobs = [self._save({**self.jobs[key], "state": "running"}) for key in keys]
                for job in jobs:
                    self.jobs[job["id"]] = job
                try:
                    requests = [self._local(job["request"]) for job in jobs]
                except Exception as error:
                    requests, results, failure = [None] * len(jobs), (), error
                else:
                    try:
                        results, failure = invoke_model(self.context, self.model, requests), None
                    except Exception as error:  # completed samples of a failed batch are kept
                        results, failure = getattr(error, "predictions", ()), error
                done = {(bundle.case_id, bundle.request_id): bundle for bundle in results}
                for job, request in zip(jobs, requests, strict=True):
                    bundle = done.get((request.case_id, request.id)) if request is not None else None
                    try:
                        if bundle is None:
                            raise failure or RuntimeError("the model returned no prediction")
                        update = {"state": "succeeded", "bundle": self._wire(bundle)}
                    except Exception as error:
                        update = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
                    self.jobs[job["id"]] = self._save({**job, **update})

    def reset(self, session: str) -> None:
        with self.lock:
            self.model.reset(session)
            self.session = session

    def sampling_state(self, restore: Mapping[str, Any] | None) -> Mapping[str, Any]:
        with self.lock:
            return self.model.sampling_state(restore)

    def invoke(self, wire: Mapping[str, Any], session: str | None) -> dict:
        request = self._local(wire)
        with self.lock:
            if self.model.spec().endpoint(request.endpoint).stateful and (
                    session is None or session != self.session):
                raise ValueError("reset this session before invoking a stateful endpoint")
            return self._wire(self.model.invoke(request))


def serve(service: ModelService, *, host: str = "127.0.0.1", port: int = 8000,
          api_key_env: str | None = None, ready=None) -> None:
    """Serve until interrupted. Non-loopback hosts require a bearer token."""
    if host not in LOOPBACK and not api_key_env:
        raise ValueError("serving beyond loopback requires --api-key-env with a bearer token")
    token = api_key(api_key_env) if api_key_env else None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, status, value=None, *, body=None, headers=()):
            data = body if body is not None else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream" if body is not None
                             else "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, item in headers:
                self.send_header(name, item)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def json_body(self):
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

        def handle_one(self):
            if token is not None and not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token):
                return self.reply(401, {"error": "unauthorized"})
            url = urlsplit(self.path)
            parts = [part for part in url.path.split("/") if part]
            try:
                if parts[:1] != ["v1"]:
                    return self.reply(404, {"error": "not found"})
                route = parts[1:]
                if self.command == "GET" and route == ["health"]:
                    return self.reply(200, {"status": "ok"})
                if self.command == "GET" and route == ["info"]:
                    return self.reply(200, service.info())
                if route[:1] == ["files"] and len(route) == 2:
                    sha = route[1]
                    if self.command == "PUT":
                        suffix = parse_qs(url.query).get("suffix", [""])[0]
                        size = int(self.headers.get("Content-Length", 0))
                        service.files.put(sha, _Limited(self.rfile, size), suffix)
                        return self.reply(201, {"sha256": sha})
                    path = service.files.find(sha)
                    if path is None:
                        return self.reply(404, {"error": "unknown file"})
                    return self.reply(200, body=path.read_bytes(), headers=(("X-Suffix", path.suffix),))
                if self.command == "POST" and route == ["jobs"]:
                    return self.reply(202, service.submit(self.json_body()["request"]))
                if self.command == "GET" and route[:1] == ["jobs"] and len(route) == 2:
                    return self.reply(200, service.status(route[1]))
                if self.command == "POST" and route == ["reset"]:
                    service.reset(str(self.json_body()["session"]))
                    return self.reply(200, {"status": "reset"})
                if self.command == "POST" and route == ["sampling_state"]:
                    return self.reply(200, {"state": service.sampling_state(self.json_body().get("restore"))})
                if self.command == "POST" and route == ["invoke"]:
                    body = self.json_body()
                    return self.reply(200, service.invoke(body["request"], body.get("session")))
                return self.reply(404, {"error": "not found"})
            except KeyError as error:
                return self.reply(404, {"error": f"unknown {error}"})
            except (ValueError, FileNotFoundError, TypeError) as error:
                return self.reply(400, {"error": str(error)})
            except Exception as error:
                return self.reply(500, {"error": f"{type(error).__name__}: {error}"})

        do_GET = do_HEAD = do_PUT = do_POST = handle_one

    service.start()
    httpd = ThreadingHTTPServer((host, port), Handler)
    try:
        if ready is not None:
            ready(httpd)
        httpd.serve_forever()
    finally:
        httpd.server_close()
        service.close()


class _Limited:
    """Read at most ``size`` bytes of a request body."""

    def __init__(self, stream, size):
        self.stream, self.left = stream, size

    def read(self, count=-1):
        if self.left <= 0:
            return b""
        data = self.stream.read(self.left if count < 0 else min(count, self.left))
        self.left -= len(data)
        return data


__all__ = ["ModelService", "serve"]
