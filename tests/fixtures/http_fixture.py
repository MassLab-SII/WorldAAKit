"""Loopback HTTP servers for local transport tests."""
from http.server import ThreadingHTTPServer
from threading import Thread


class LocalServer(ThreadingHTTPServer):
    """Poll frequently so teardown does not wait half a second per request fixture."""

    def __init__(self, handler):
        super().__init__(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    def close(self):
        self.shutdown()
        self.thread.join()
        self.server_close()
