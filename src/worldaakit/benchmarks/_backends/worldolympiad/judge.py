"""The native harness's HTTP interface backed by a framework CHAT role."""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..._shared.chat_judges import OpenAIChat
from .qwen_judge import Qwen3VLNative

SCORERS = {
    "judge": (
        (Qwen3VLNative, "default", ('message', 'usage')),
        (OpenAIChat, "chat", ('message', 'usage')),
    ),
}


@contextmanager
def serve(judge):
    failures = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {"status": "ok"})

        def do_POST(self):
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = judge.invoke({"messages": payload["messages"]})
                response = {"choices": [{"index": 0, "message": result.outputs["message"].data,
                                          "finish_reason": "stop"}]}
                if "usage" in result.outputs:
                    response["usage"] = result.outputs["usage"].data
                self.reply(200, response)
            except Exception as error:
                failures.append(error)
                self.reply(500, {"error": str(error)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
        if failures:
            raise failures[0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
