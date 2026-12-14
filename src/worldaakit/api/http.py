"""One small HTTP transport for API adapters.

It validates the base URL, never follows redirects (a credential must not leave
the configured host), reads the credential from an environment variable, redacts
it from every error, and reports timing for failed calls. Each call is a single
attempt: whether a request may be repeated is provider-specific, so retry policy
belongs to the adapter.
"""

from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


def base_url(value: str, *, allow_http: bool = False) -> str:
    """An HTTP(S) URL without credentials, query or fragment.

    Plain HTTP is accepted for loopback services, or elsewhere with ``allow_http``.
    """
    text = str(value).strip().rstrip("/")
    parts = urlsplit(text)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
            or parts.password or parts.query or parts.fragment):
        raise ValueError(f"base_url must be an HTTP(S) URL without credentials, query or fragment: {text}")
    if parts.scheme == "http" and parts.hostname not in LOOPBACK and not allow_http:
        raise ValueError(f"base_url must use HTTPS for a non-loopback host: {text}")
    return text


def api_key(name: str) -> str:
    """The credential in environment variable ``name`` (the CLI loads ``.env`` first)."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"set {name} in the environment or in .env (worldaakit --env-file)")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} contains a line break")
    return value


def image_data_uri(path: str | Path, mime_type: str | None = None) -> str:
    path = Path(path)
    mime_type = mime_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime_type};base64," + base64.b64encode(path.read_bytes()).decode()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the 3xx response surfaces as an HttpStatusError


class HttpStatusError(RuntimeError):
    """The server answered with a non-2xx status; ``detail`` is the redacted body."""

    def __init__(self, method: str, status: int, detail: str, *, request_id: str | None = None,
                 location: str | None = None):
        self.method, self.status, self.detail, self.request_id = method, status, detail, request_id
        self.location = location
        super().__init__(f"{method} HTTP {status}: {detail[:1500]}")


class HttpTransportError(OSError):
    """No complete response arrived; a POST may still have reached the server."""

    def __init__(self, method: str, reason: BaseException, message: str, *,
                 timeout: float, elapsed: float, phase: str):
        self.method, self.reason, self.phase = method, reason, phase
        super().__init__(
            f"{method} transport error: {message}; "
            f"timeout={timeout:g}s, elapsed={elapsed:.1f}s, phase={phase}"
        )


class HttpClient:
    """JSON calls and downloads against one base URL."""

    def __init__(self, url: str, *, api_key_env: str | None = None, timeout: float = 120.0,
                 headers: dict[str, str] | None = None, allow_http: bool = False,
                 use_proxy: bool = True):
        self.base_url = base_url(url, allow_http=allow_http)
        self.timeout = float(timeout)
        self.secret = api_key(api_key_env) if api_key_env else ""
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        if self.secret:
            self.headers["Authorization"] = "Bearer " + self.secret
        handlers = [NoRedirect()] + ([] if use_proxy else [urllib.request.ProxyHandler({})])
        self.opener = urllib.request.build_opener(*handlers)

    def redact(self, text: str) -> str:
        return text.replace(self.secret, "[REDACTED]") if self.secret else text

    def url(self, path: str) -> str:
        return path if path.startswith(("http://", "https://")) else self.base_url + path

    def _open(self, method, url, data, headers, timeout, read):
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        timeout = self.timeout if timeout is None else float(timeout)
        started, phase = time.monotonic(), "open"
        try:
            try:
                response = self.opener.open(request, timeout=timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                phase = "read_body"
                if isinstance(response, urllib.error.HTTPError):
                    detail = self.redact(response.read().decode(errors="replace"))
                    raise HttpStatusError(method, response.code, detail,
                                          request_id=response.headers.get("X-Request-ID"),
                                          location=self.redact(response.headers.get("Location", "")) or None)
                return read(response)
        except (OSError, http.client.HTTPException) as error:
            raise HttpTransportError(
                method, error, self.redact(str(error)), timeout=timeout,
                elapsed=time.monotonic() - started, phase=phase,
            ) from None

    def send(self, method: str, path: str, body=None, *, timeout: float | None = None) -> str:
        """One attempt; the redacted response text, or HttpStatusError/HttpTransportError."""
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        return self._open(method, self.url(path), data, self.headers, timeout,
                          lambda response: self.redact(response.read().decode(errors="replace")))

    def json(self, method: str, path: str, body=None, *, timeout: float | None = None) -> dict:
        text = self.send(method, path, body, timeout=timeout)
        try:
            value = json.loads(text)
        except ValueError:
            raise ValueError(f"{method} {path}: response is not JSON: {text[:200]}") from None
        if not isinstance(value, dict):
            raise ValueError(f"{method} {path}: response is not a JSON object")
        return value

    def stream(self, method: str, path: str, body, read, *, timeout: float | None = None):
        """Pass redacted event lines to the decoder while the response is open."""
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        headers = {**self.headers, "Accept": "text/event-stream"}
        return self._open(method, self.url(path), data, headers, timeout,
                          lambda response: read(self.redact(line.decode(errors="replace")) for line in response))

    def put_file(self, path: str, source: str | Path, *, timeout: float | None = None) -> str:
        """Upload a file's bytes with PUT; the redacted response text."""
        headers = {**self.headers, "Content-Type": "application/octet-stream"}
        return self._open("PUT", self.url(path), Path(source).read_bytes(), headers, timeout,
                          lambda response: self.redact(response.read().decode(errors="replace")))

    def download(self, url: str, destination: str | Path, *, timeout: float | None = None) -> Path:
        """Stream to a temporary file, then rename; callers validate the content.

        The credential is sent only to the API host, never to signed storage URLs."""
        url = self.url(url)
        same_host = urlsplit(url)[:2] == urlsplit(self.base_url)[:2]
        headers = {"Authorization": self.headers["Authorization"]} if same_host and self.secret else {}
        destination = Path(destination)
        partial = destination.with_name(destination.name + ".part")

        def read(response):
            with partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)

        try:
            self._open("GET", url, None, headers, timeout, read)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        return destination


__all__ = [
    "HttpClient",
    "HttpStatusError",
    "HttpTransportError",
    "NoRedirect",
    "api_key",
    "base_url",
    "image_data_uri",
]
