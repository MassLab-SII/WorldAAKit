"""A registered model served elsewhere by ``worldaakit serve``.

Setting the model option ``endpoint_url`` makes the runner use ``RemoteModel.of(adapter)``
instead of the local adapter. It checks that the server runs the same adapter version
with the same result-defining options, so local and remote runs share one cache
identity; uploads inputs and downloads outputs by SHA-256; and goes through the shared
asynchronous driver, so accepted jobs survive client restarts. Stateful endpoints (step-wise
policies, which official harnesses reach through ``api.channel``) are called synchronously.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import quote

from ..adapter import AsyncModelAdapter, ModelAdapter
from ..options import declared_options
from ..contracts import ArtifactBundle, Operation, Request
from ..io import digest_file
from .http import HttpClient, HttpStatusError
from .server import identity, map_files


class RemoteModel(AsyncModelAdapter):
    target: ClassVar[type[ModelAdapter]] = ModelAdapter

    @classmethod
    @lru_cache(maxsize=None)
    def of(cls, target: type[ModelAdapter]) -> type[RemoteModel]:
        """The remote form of ``target``: its contract, executed by a server."""
        return type(f"Remote{target.__name__}", (cls,), {
            "target": target, "id": target.id, "name": target.name,
            "options": declared_options(target), "__module__": __name__,
        })

    @classmethod
    def spec(cls):
        return cls.target.spec()

    @classmethod
    def classify(cls, error, *, options=None):
        return cls.target.classify(error, options=options)

    def __init__(self, options=None):
        super().__init__(options)
        if not self.options.get("endpoint_url"):
            raise ValueError(f"{self.id}: a remote model needs the option endpoint_url")
        # The server batches queued jobs; keep several in flight by default.
        self.options.setdefault("concurrency", 8)
        self._http: HttpClient | None = None

    def runtime_for_run(self):
        return None   # the server prepared the model's environment; nothing to check here

    def start(self, context):
        super().start(context)
        self._http = HttpClient(self.options["endpoint_url"], api_key_env=self.options.get("api_key_env"),
                                allow_http=self.options.get("allow_http", False),
                                timeout=self.options.get("request_timeout_seconds", 120))
        info = self._http.json("GET", "/v1/info")
        if info.get("bound_protocol") and self.bound_protocol and self.bound_protocol != info["bound_protocol"]:
            raise ValueError(f"{self.id}: server is bound to {info['bound_protocol']}")
        if info.get("model") != self.target.spec().to_dict():
            raise ValueError(f"{self.id}: the server at {self._http.base_url} runs a different "
                             f"adapter contract")
        expected = identity(self.target, self.options)
        if info.get("identity") != expected:
            raise ValueError(f"{self.id}: server options {info.get('identity', {}).get('options')} "
                             f"differ from this run's {expected['options']}")

    def close(self):
        self._http = None
        super().close()

    def _upload(self, request: Request) -> dict:
        def upload(artifact):
            path = Path(artifact["uri"])
            sha = artifact.get("sha256") or digest_file(path)
            suffix = path.suffix.lower()
            try:
                self._http.send("HEAD", f"/v1/files/{sha}")
            except HttpStatusError as error:
                if error.status != 404:
                    raise
                self._http.put_file(f"/v1/files/{sha}?suffix={quote(suffix)}", path)
            return {**artifact, "uri": "sha256:" + sha, "sha256": sha, "suffix": suffix}

        return map_files(request.to_dict(), upload)

    def _bundle(self, request: Request, value) -> ArtifactBundle:
        if not isinstance(value, dict) or "case_id" not in value:
            return super()._bundle(request, value)

        def download(artifact):
            sha = str(artifact["uri"]).removeprefix("sha256:")
            target = self.context.output_path(request, sha[:16] + artifact.get("suffix", ""))
            self._http.download(f"/v1/files/{sha}", target)
            if digest_file(target) != sha:
                raise ValueError(f"{self.id}: downloaded output does not match its SHA-256")
            return {k: v for k, v in {**artifact, "uri": str(target)}.items() if k != "suffix"}

        bundle = ArtifactBundle.from_dict(map_files(value, download))
        bundle = replace(bundle, provenance={**bundle.provenance, "served_by": self._http.base_url})
        return super()._bundle(request, bundle)

    def submit(self, request: Request) -> Operation:
        job = self._http.json("POST", "/v1/jobs", {"request": self._upload(request)})
        return Operation(job["id"], state=job["state"], metadata={"request": request.to_dict()})

    def poll(self, operation: Operation) -> Operation:
        job = self._http.json("GET", f"/v1/jobs/{operation.id}")
        state = {"queued": "running", "running": "running"}.get(job["state"], job["state"])
        return replace(operation, state=state, metadata={**operation.metadata, "job": job})

    def collect(self, operation: Operation) -> ArtifactBundle:
        job = operation.metadata.get("job") or self._http.json("GET", f"/v1/jobs/{operation.id}")
        if job["state"] != "succeeded":
            raise RuntimeError(f"remote job {operation.id} {job['state']}: {job.get('error')}")
        return job["bundle"]

    def reset(self, session_id: str) -> None:
        self._http.json("POST", "/v1/reset", {"session": session_id})
        self.session_id = session_id

    def sampling_state(self, restore=None):
        return self._http.json("POST", "/v1/sampling_state", {"restore": restore})["state"]

    def predict(self, request: Request) -> Any:
        """Synchronous call, used for stateful endpoints such as step-wise policies."""
        return self._http.json("POST", "/v1/invoke", {"request": self._upload(request),
                                                     "session": getattr(self, "session_id", None)})


__all__ = ["RemoteModel"]
