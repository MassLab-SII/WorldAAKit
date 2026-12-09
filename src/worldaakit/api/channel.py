"""A model handle across a process boundary, for an official harness's own process.

An official evaluation harness runs its episode loop in its own interpreter (a simulator's)
and asks the policy for actions there. ``Model.serve()`` exposes the lane's model handle on a
loopback URL for the duration of a task; inside the harness process ``connect(url)`` returns a
client whose ``invoke`` takes plain values (arrays, text, JSON) by the benchmark's own port
names. Every call still goes through the handle: binding, validation and provenance. The
client needs only the standard library, and Pillow to send images as arrays.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import tempfile
import threading
import urllib.error
import urllib.request
from uuid import uuid4


@contextmanager
def serve(model):
    """Serve ``model`` (a ``Model`` handle) on 127.0.0.1 until the block exits; yields its URL.
    Calls are serialized. A failure inside the block is re-raised as the model's own error
    when a model call failed first, since that is what the harness process died of."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from ..contracts.artifacts import artifact_value_to_dict

    token, lock, failures = secrets.token_hex(16), threading.Lock(), []
    info = {"model": getattr(model, "identity", None), "endpoint": model.endpoint.to_dict(),
            "inputs": {name: port.type_id for name, port in model.inputs.items()},
            "ports": {name: port.to_dict() for name, port in model.ports.items()}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def route(self):
            prefix = f"/{token}/"
            return self.path[len(prefix):] if self.path.startswith(prefix) else None

        def do_GET(self):
            if self.route() != "info":
                return self.reply(404, {"error": "not found"})
            self.reply(200, info)

        def do_POST(self):
            route = self.route()
            if route not in ("invoke", "reset", "sampling_state"):
                return self.reply(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                with lock:
                    if route == "reset":
                        model.reset(str(body["session"]))
                        value = {}
                    elif route == "sampling_state":
                        value = {"state": model.sampling_state(body.get("restore"))}
                    else:
                        bundle = model.invoke(body["inputs"], turn=body.get("turn"),
                                              parameters=body.get("parameters"))
                        value = {"outputs": {name: artifact_value_to_dict(item)
                                             for name, item in bundle.outputs.items()},
                                 "provenance": bundle.provenance}
            except Exception as error:
                failures.append(error)
                return self.reply(500, {"error": f"{type(error).__name__}: {error}"})
            self.reply(200, value)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, name="model-channel", daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/{token}"
    except BaseException as error:
        if failures and not isinstance(error, KeyboardInterrupt):
            raise failures[0] from error
        raise
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class Channel:
    """The model behind a ``serve`` URL. ``invoke`` sends arrays for image ports as lossless
    PNG files (deleted once answered), ``Path`` values as files and anything else as JSON, and
    returns each output's value (a file output as its path). ``provenance`` is the last answer's.
    Use it as a context manager to remove the temporary directory it sends files from."""

    def __init__(self, url: str, *, directory: str | Path | None = None, timeout_seconds: float = 3600):
        self.url, self.timeout_seconds = url.rstrip("/"), timeout_seconds
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._owned = None if directory else tempfile.TemporaryDirectory(prefix="worldaakit-channel-")
        self.directory = Path(directory or self._owned.name)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.info = self._call("info")
        self.provenance: dict = {}

    def __enter__(self) -> "Channel":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        if self._owned is not None:
            self._owned.cleanup()

    @property
    def endpoint(self) -> dict:
        """The bound model endpoint: its ports, with their semantic ``constraints``."""
        return self.info["endpoint"]

    @property
    def model(self) -> dict | None:
        """Which model answers: ``{"id", "version", "options", "content"}`` (``Model.identity``)."""
        return self.info["model"]

    @property
    def ports(self) -> dict:
        """The model's bound ports by the benchmark's names, with what it declared about each value."""
        return self.info["ports"]

    def reset(self, session: str) -> None:
        self._call("reset", {"session": session})

    def sampling_state(self, restore: dict | None = None) -> dict:
        """The model's sampling state (its RNG), after restoring ``restore`` when given: what a
        harness saves around an episode to resume or retry it exactly."""
        return self._call("sampling_state", {"restore": restore})["state"]

    def invoke(self, inputs: dict, *, turn: int | None = None, parameters: dict | None = None) -> dict:
        files: list[Path] = []
        try:
            answer = self._call("invoke", {"inputs": {name: self._encode(name, value, files)
                                                      for name, value in inputs.items()},
                                           "turn": turn, "parameters": parameters})
        finally:
            for path in files:
                path.unlink(missing_ok=True)
        self.provenance = answer["provenance"]
        return {name: _decode(value) for name, value in answer["outputs"].items()}

    def _encode(self, name, value, files):
        kind = self.info["inputs"].get(name)
        if isinstance(value, (list, tuple)) and kind == "core.image":
            return [self._encode(name, item, files) for item in value]
        if isinstance(value, Path):
            return {"type_id": kind, "uri": str(value)}
        if kind == "core.image" and hasattr(value, "__array__"):
            from PIL import Image

            path = self.directory / f"{uuid4().hex}.png"
            Image.fromarray(value).save(path, compress_level=1)
            files.append(path)
            return {"type_id": kind, "uri": str(path), "mime_type": "image/png"}
        return value

    def _call(self, route, body=None):
        data = None if body is None else json.dumps(body, default=_plain, allow_nan=False).encode()
        request = urllib.request.Request(f"{self.url}/{route}", data=data,
                                         headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = json.loads(error.read() or b"{}").get("error", error.reason)
            raise RuntimeError(f"model call {route} failed: {detail}") from None


def _plain(value):
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value["data"] if value.get("data") is not None else value["uri"]


def connect(url: str, **options) -> Channel:
    """The model a benchmark served with ``Model.serve()``, from the harness's process."""
    return Channel(url, **options)


__all__ = ["Channel", "connect", "serve"]
