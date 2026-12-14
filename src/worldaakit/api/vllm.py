"""A chat model served by vLLM inside its own environment.

``VllmChat.start`` launches ``vllm.entrypoints.openai.api_server`` for the checkpoint on a free
loopback port, tensor-parallel over the replica's visible GPUs (``gpus`` and ``gpus_per_worker``
choose the replicas), waits for it and then speaks chat completions to it; ``close`` stops it.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from worldaakit._engine.runtime import _owned_listener
from worldaakit.api.http import HttpClient
from worldaakit.api.chat import ChatCompletions, ParallelChat
from worldaakit.paths import default_checkpoint
from worldaakit.runtime import OFFLINE, Runtime
from worldaakit.options import Option


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _PortConflict(RuntimeError):
    """Another worker bound the port between selection and vLLM startup."""


def wait_for_server(process, port: int, timeout: float) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        if process.poll() is not None:
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError as error:
                    if error.errno == errno.EADDRINUSE:
                        raise _PortConflict(f"vLLM port {port} is already in use") from error
            raise RuntimeError(f"vLLM server exited with code {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    if _owned_listener(process.pid, "127.0.0.1", port) is False:
                        raise _PortConflict(f"vLLM does not own the listener on port {port}")
                    return
        except (URLError, TimeoutError, OSError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"vLLM server did not become ready within {timeout:g}s")
        time.sleep(1)


def visible_gpus() -> int:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return len([item for item in value.split(",") if item.strip()]) if value else 1


class VllmServer:
    """One worker-owned server. The caller chooses the chat client and media format."""

    options = {
        "tensor_parallel_size": Option(int, scope="runtime", description="GPUs per replica; default: all visible GPUs"),
        "gpu_memory_utilization": Option((int, float), default=0.9, scope="runtime"),
        "max_model_len": Option(int, default=32768, description="context length the server accepts"),
        "server_args": Option(list, scope="runtime", description="extra arguments of the vLLM server"),
    }
    runtime = Runtime(environment="worldaakit-core", assets=("{checkpoint}",), shard=True, variables=OFFLINE,
                      checks=("import vllm; from vllm.platforms import current_platform; "
                              "import vllm.entrypoints.openai.api_server",))
    _server = None

    @staticmethod
    def command(adapter, checkpoint: Path, port: int, name: str, extra_args=(), *, parallel_size=None) -> list[str]:
        return [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(checkpoint), "--served-model-name", name, "--host", "127.0.0.1",
            "--port", str(port),
            "--tensor-parallel-size", str(parallel_size or adapter.option("tensor_parallel_size") or visible_gpus()),
            "--gpu-memory-utilization", str(adapter.option("gpu_memory_utilization")),
            "--max-model-len", str(adapter.option("max_model_len")),
            *extra_args, *(str(item) for item in adapter.options.get("server_args") or ()),
        ]

    def start(self, adapter, context, checkpoint: Path) -> HttpClient:
        if self._server is not None:
            raise RuntimeError("vLLM server already started. Close it before restarting.")
        try:
            return self._start(adapter, context, checkpoint)
        except _PortConflict:
            return self._start(adapter, context, checkpoint)

    def _start(self, adapter, context, checkpoint):
        port = free_port()
        command = adapter.server_command(checkpoint, port)
        log = Path(context.work_dir) / f"{adapter.id}-vllm.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        # Inherits the worker's process group, so cancelling the runtime also reaps the engine.
        with log.open("ab") as log_handle:
            self._server = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT,
                                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            wait_for_server(self._server, port, float(adapter.options.get("startup_timeout_seconds", 900)))
            return HttpClient(f"http://127.0.0.1:{port}/v1", use_proxy=False,
                              timeout=adapter.options.get("request_timeout_seconds", 300))
        except BaseException:
            self.close()
            raise

    def close(self):
        server = self._server
        self._server = None
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


class VllmChat(ParallelChat):
    """A checkpoint served by vLLM; subclasses name the model and may add server arguments."""

    options = {
        **VllmServer.options,
        "enable_thinking": Option(bool, description="chat_template_kwargs.enable_thinking; unset keeps the template default"),
        "frame_count": Option(int, default=8, description="frames sampled from a video input (frame-based models)"),
    }
    runtime = VllmServer.runtime
    tags = ("vision-language", "vllm")
    concurrency = 8
    served_name: str | None = None
    video_input = "frames"
    video_max_height: int | None = None
    sampling: dict = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        default_checkpoint(cls)

    def __init__(self, options=None):
        super().__init__(options)
        self.server = VllmServer()

    def checkpoint_dir(self) -> Path:
        return self.path("checkpoint")

    def server_arguments(self) -> list[str]:
        return []

    def extra_body(self) -> dict:
        body = dict(self.sampling)
        if self.option("enable_thinking") is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(self.option("enable_thinking"))}
        return body

    def server_command(self, checkpoint: Path, port: int) -> list[str]:
        return VllmServer.command(self, checkpoint, port, self.served_name or checkpoint.name, self.server_arguments())

    def start(self, context):
        checkpoint = self.checkpoint_dir()
        name = self.served_name or checkpoint.name
        http = self.server.start(self, context, checkpoint)
        self.client = ChatCompletions(
            http, model=name, frames_dir=Path(context.work_dir) / "frames" / self.id,
            frame_count=self.option("frame_count"), extra_body=self.extra_body(),
            video_input=self.video_input, video_max_height=self.video_max_height)
        super().start(context)

    def complete(self, messages, parameters, request):
        return self.client.complete(messages, parameters)

    def close(self):
        self.client = None
        self.server.close()
        super().close()


__all__ = ["VllmChat", "VllmServer", "free_port", "wait_for_server"]
