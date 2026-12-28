from http.server import BaseHTTPRequestHandler
import json
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from http_fixture import LocalServer
from worldaakit.api.http import (
    HttpClient,
    HttpStatusError,
    HttpTransportError,
    api_key,
    base_url,
)


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, headers=()):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/redirect":
                self.reply(302, b"", [("Location", "http://127.0.0.1:1/stolen")])
            elif self.path == "/redirect-secret":
                self.reply(302, b"", [("Location", "https://storage.example/video?key=secret-token")])
            elif self.path == "/error":
                self.reply(500, {"echo": self.headers.get("Authorization")})
            elif self.path == "/video":
                self.reply(200, b"media-bytes")
            else:
                self.reply(200, {"ok": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            self.reply(200, {"received": body})

    httpd = LocalServer(Handler)
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", seen
    finally:
        httpd.close()


@pytest.fixture
def client(server, monkeypatch):
    monkeypatch.setenv("FIXTURE_KEY", "secret-token")
    return HttpClient(server[0], api_key_env="FIXTURE_KEY", use_proxy=False)


def test_base_urls_reject_credentials_queries_and_remote_plain_http():
    assert base_url("https://api.example/v1/") == "https://api.example/v1"
    assert base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000"
    assert base_url("http://gateway.lan/v1", allow_http=True) == "http://gateway.lan/v1"
    for value in ("http://gateway.lan/v1", "https://user:pw@api.example", "https://api.example?key=x",
                  "ftp://api.example", "https://api.example/#x"):
        with pytest.raises(ValueError):
            base_url(value)


def test_credentials_come_only_from_the_environment(monkeypatch):
    monkeypatch.delenv("FIXTURE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FIXTURE_KEY"):
        api_key("FIXTURE_KEY")
    monkeypatch.setenv("FIXTURE_KEY", "a\nb")
    with pytest.raises(ValueError):
        api_key("FIXTURE_KEY")


def test_json_calls_send_the_bearer_credential(client, server):
    assert client.json("POST", "/tasks", {"prompt": "cat"}) == {"received": {"prompt": "cat"}}
    assert client.json("GET", "/tasks/1") == {"ok": True}
    assert server[1][-1] == ("/tasks/1", "Bearer secret-token")


def test_redirects_are_errors_and_bodies_are_redacted(client, server):
    with pytest.raises(HttpStatusError) as caught:
        client.send("GET", "/redirect")
    assert caught.value.status == 302
    assert caught.value.location == "http://127.0.0.1:1/stolen"
    assert [path for path, _ in server[1]] == ["/redirect"]
    with pytest.raises(HttpStatusError) as redirect:
        client.send("GET", "/redirect-secret")
    assert redirect.value.location == "https://storage.example/video?key=[REDACTED]"
    with pytest.raises(HttpStatusError) as caught:
        client.send("GET", "/error")
    assert caught.value.status == 500
    assert "secret-token" not in str(caught.value)
    assert "[REDACTED]" in caught.value.detail


def test_transport_failures_report_timing_and_phase(monkeypatch):
    client = HttpClient("http://127.0.0.1", timeout=2, use_proxy=False)
    refusal = URLError(ConnectionRefusedError("connection refused"))
    monkeypatch.setattr(client.opener, "open", Mock(side_effect=refusal))
    with pytest.raises(HttpTransportError) as caught:
        client.send("POST", "/tasks", {})
    assert caught.value.reason is refusal
    message = str(caught.value)
    assert message.startswith("POST transport error: ")
    assert "timeout=2s" in message and "phase=open" in message


def test_downloads_are_atomic_and_never_leak_the_credential(client, server, tmp_path):
    target = client.download("/video", tmp_path / "video.mp4")
    assert target.read_bytes() == b"media-bytes"
    assert server[1][-1] == ("/video", "Bearer secret-token")
    other = server[0].replace("127.0.0.1", "localhost") + "/video"
    client.download(other, tmp_path / "signed.mp4")
    assert server[1][-1] == ("/video", None)
    with pytest.raises(HttpStatusError):
        client.download("/error", tmp_path / "broken.mp4")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["signed.mp4", "video.mp4"]
