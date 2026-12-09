"""A chat model served by vLLM inside its own environment.

``VllmChat.start`` launches ``vllm.entrypoints.openai.api_server`` for the checkpoint on a free
loopback port, tensor-parallel over the replica's visible GPUs (``gpus`` and ``gpus_per_worker``
choose the replicas), waits for it and then speaks chat completions to it; ``close`` stops it.
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from worldaakit.api.http import HttpClient
from worldaakit.api.chat import ChatCompletions, ParallelChat
from worldaakit.paths import default_checkpoint
from worldaakit.runtime import OFFLINE, Runtime
from worldaakit.options import Option


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_server(process, port: int, timeout: float) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, OSError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"vLLM server did not become ready within {timeout:g}s")
        time.sleep(1)


def visible_gpus() -> int:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return len([item for item in value.split(",") if item.strip()]) if value else 1


class VllmChat(ParallelChat):
    """A checkpoint served by vLLM; subclasses name the model and may add server arguments."""

    options = {
        "tensor_parallel_size": Option(int, scope="runtime", description="GPUs per replica; default: all visible GPUs"),
        "gpu_memory_utilization": Option((int, float), default=0.9, scope="runtime"),
        "max_model_len": Option(int, default=32768, description="context length the server accepts"),
        "server_args": Option(list, scope="runtime", description="extra arguments of the vLLM server"),
        "enable_thinking": Option(bool, description="chat_template_kwargs.enable_thinking; unset keeps the template default"),
        "frame_count": Option(int, default=8, description="frames sampled from a video input (frame-based models)"),
    }
    runtime = Runtime(environment="worldaakit-core", assets=("{checkpoint}",), shard=True, variables=OFFLINE,
                      checks=("import vllm; from vllm.platforms import current_platform; "
                              "import vllm.entrypoints.openai.api_server",))
    tags = ("vision-language", "vllm")
    concurrency = 8
    served_name: str | None = None
    video_input = "frames"
    video_max_height: int | None = None
    sampling: dict = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        default_checkpoint(cls)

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
        name = self.served_name or checkpoint.name
        return [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(checkpoint), "--served-model-name", name, "--host", "127.0.0.1",
                "--port", str(port),
                "--tensor-parallel-size", str(self.option("tensor_parallel_size") or visible_gpus()),
                "--gpu-memory-utilization", str(self.option("gpu_memory_utilization")),
                "--max-model-len", str(self.option("max_model_len")),
                *self.server_arguments(), *(str(item) for item in self.options.get("server_args") or ())]

    def start(self, context):
        super().start(context)
        checkpoint = self.checkpoint_dir()
        port = free_port()
        command = self.server_command(checkpoint, port)
        log = Path(context.work_dir) / f"{self.id}-vllm.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        # Inherits the worker's process group, so cancelling the runtime also reaps the engine.
        with log.open("ab") as log_handle:
            self._server = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT,
                                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            wait_for_server(self._server, port, float(self.options.get("startup_timeout_seconds", 900)))
        except BaseException:
            self._stop()
            raise
        self.client = ChatCompletions(
            HttpClient(
                f"http://127.0.0.1:{port}/v1",
                timeout=self.options.get("request_timeout_seconds", 300),
                use_proxy=False,
            ),
            model=self.served_name or checkpoint.name, frames_dir=Path(context.work_dir) / "frames" / self.id,
            frame_count=self.option("frame_count"), extra_body=self.extra_body(),
            video_input=self.video_input, video_max_height=self.video_max_height)

    def complete(self, messages, parameters, request):
        return self.client.complete(messages, parameters)

    def _stop(self):
        server = getattr(self, "_server", None)
        self._server = None
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

    def close(self):
        self.client = None
        self._stop()
        super().close()


__all__ = ["VllmChat", "free_port", "wait_for_server"]
