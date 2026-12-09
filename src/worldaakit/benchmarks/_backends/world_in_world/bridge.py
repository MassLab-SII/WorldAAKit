"""The world-model socket protocol of the pinned World-in-World solvers, served from a
WorldAAKit model.

``downstream/solver_*.py`` and the Manipulation planners send one framed request per
look-ahead batch: a 4-byte big-endian length followed by a pickle of
``{"b_action", "save_dirs", "request_model_name", "b_image"?, "return_objects"?}``.
The reply is ``{"save_dirs", "pred_frames"}`` with ``pred_frames`` as uint8
``[b, FRAME_COUNT, 3, H, W]``. The text-conditioned servers in the pinned
``downstream/api_models`` turn each action sequence into a prompt, run an
image-to-video pipeline and uniformly sample the output. This module does exactly
that against any model bound through ``generation.image_text_to_video``, so the world
model under test needs no World-in-World code.
"""

from __future__ import annotations

import json
import pickle
import shutil
import socket
import struct
import threading
import time
from pathlib import Path

from worldaakit.contracts import Artifact, Request
from worldaakit.io import digest_file, stable_hash

FRAME_COUNT = 14  # igenex_n_frame in the solvers; --num_output_frames in the servers
FRAME_SIZE = (480, 480)  # downstream/utils/workers_cfg.OUT_WIDTH / OUT_HEIGHT
ACTION_NAMES = {0: "placeholder", 1: "forward", 2: "turn_left", 3: "turn_right", 4: "stop"}


def action_phrases(action_ids):
    """``convert_actions_from_id_to_str(..., add_unitlen=True)`` from the pinned servers."""
    phrases = []
    for value in action_ids:
        name = ACTION_NAMES[int(value)]
        if name == "forward":
            name = "forward 0.2m"
        elif "turn" in name:
            name = f"{name} 22.5°"
        phrases.append(name)
    return phrases


def prompt_for(task_type, action):
    """The prompt a pinned text-conditioned server builds for one batch entry."""
    if task_type == "navigation":
        # process_b_action_nav: the first id is the start marker and is skipped.
        return f"Follow this sequence of camera motions: {action_phrases(list(action)[1:])!s}."
    if task_type == "manipulation":
        return f"Follow the instruction to move the robotic arm: {action}."
    raise ValueError(f"unsupported World-in-World task type: {task_type}")


def _recv_exactly(sock, size):
    buffer = bytearray()
    while len(buffer) < size:
        chunk = sock.recv(min(1 << 20, size - len(buffer)))
        if not chunk:
            raise EOFError(f"connection closed after {len(buffer)} of {size} bytes")
        buffer.extend(chunk)
    return bytes(buffer)


def read_framed(sock):
    header = _recv_exactly(sock, 4)
    return pickle.loads(_recv_exactly(sock, struct.unpack(">I", header)[0]))


def write_framed(sock, value):
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">I", len(data)) + data)


def read_video_frames(path):
    """RGB uint8 HWC frames of a video file, via OpenCV or PyAV."""
    frames = []
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        capture = cv2.VideoCapture(str(path))
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
    if not frames:
        try:
            import av
        except ImportError as error:
            if cv2 is None:
                raise RuntimeError("decoding world-model videos needs opencv-python or PyAV "
                                   "in the WorldAAKit core environment") from error
        else:
            with av.open(str(path)) as container:
                frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError(f"the world model returned a video without decodable frames: {path}")
    return frames


def sample_frames(frames, count):
    """``images_to_tensor(uni_samp=count)``: linspace sampling, padding with the last frame."""
    if len(frames) >= count:
        import numpy as np

        indices = np.linspace(0, len(frames) - 1, count).astype(int).tolist()
    else:
        indices = list(range(len(frames))) + [len(frames) - 1] * (count - len(frames))
    return [frames[index] for index in indices]


def resize_frame(frame, size):
    """``images_to_tensor`` without center_crop: a bicubic resize to (width, height)."""
    import numpy as np
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize(tuple(size), Image.BICUBIC), dtype=np.uint8)


def save_image(array, path):
    """Write a uint8 CHW (or HWC) array as PNG."""
    import numpy as np
    from PIL import Image

    array = np.asarray(array)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = array.transpose(1, 2, 0)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    Image.fromarray(array.astype(np.uint8)).save(path)


class WorldModelBridge:
    """Serve ``model`` on a loopback port speaking the solver's world-model protocol.

    ``model`` is the framework's model handle (``invoke``, ``endpoint``, ``binding``).
    Batches are served one at a time. The first failure is kept in ``error`` and closes
    every client, so the solver stops instead of continuing without imaginations.
    """

    def __init__(self, model, *, case, parameters, task_type, work_dir,
                 frame_count=FRAME_COUNT, frame_size=FRAME_SIZE, host="127.0.0.1"):
        self.model, self.case, self.parameters = model, case, dict(parameters)
        self.task_type = task_type
        self.frame_count = int(frame_count)
        self.frame_size = tuple(int(value) for value in frame_size)
        self.work_dir = Path(work_dir) / "world-model"
        self.log_path = self.work_dir / "calls.jsonl"
        self.host = host
        self.calls = 0
        self.model_identity = None
        self.error = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._listener = None
        self._clients = []
        self._threads = []

    @property
    def address(self):
        return f"{self.host}:{self._listener.getsockname()[1]}"

    def __enter__(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._listener = socket.create_server((self.host, 0))
        self._listener.settimeout(0.5)
        self._spawn(self._accept)
        return self

    def __exit__(self, *exception):
        self.close()

    def close(self):
        self._closed.set()
        for sock in (self._listener, *self._clients):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=5)

    def _spawn(self, target, *arguments):
        thread = threading.Thread(target=target, args=arguments, name="worldaakit-wiw-bridge", daemon=True)
        thread.start()
        self._threads.append(thread)

    def _accept(self):
        while not self._closed.is_set():
            try:
                connection, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            connection.settimeout(None)
            self._clients.append(connection)
            self._spawn(self._serve, connection)

    def _serve(self, connection):
        try:
            while not self._closed.is_set():
                try:
                    request = read_framed(connection)
                except (EOFError, OSError):
                    return
                write_framed(connection, self.handle(request))
        except Exception as error:  # noqa: BLE001 - surfaced by the rollout
            if self.error is None:
                self.error = error
            self.close()
        finally:
            try:
                connection.close()
            except OSError:
                pass

    def handle(self, request):
        """One look-ahead batch: a prompt and a model call per entry, frames back."""
        if not isinstance(request, dict) or any(key not in request for key in ("b_action", "save_dirs")):
            raise ValueError("world-model requests carry b_action and save_dirs")
        actions, save_dirs = request["b_action"], [str(item) for item in request["save_dirs"]]
        images = request.get("b_image")
        if len(actions) != len(save_dirs) or (images is not None and len(images) != len(save_dirs)):
            raise ValueError("world-model request batch sizes differ")
        import numpy as np

        with self._lock:
            frames = []
            for index, save_dir in enumerate(save_dirs):
                self.calls += 1
                directory = self.work_dir / f"call-{self.calls:06d}"
                directory.mkdir(parents=True, exist_ok=True)
                image = directory / "cond_rgb.png"
                if images is not None:
                    # The pinned solver sends b_image as CHW, including tiny CPU fixtures
                    # whose width may otherwise be mistaken for a channel dimension.
                    save_image(np.asarray(images[index]).transpose(1, 2, 0), image)
                else:  # the pinned servers load the solver's cond_rgb.png
                    shutil.copyfile(Path(save_dir) / "cond_rgb.png", image)
                prompt = self.prompt_for(actions[index], save_dir, request, index)
                frames.append(self._imagine(self.calls, prompt, image, save_dir,
                                            request.get("request_model_name")))
            return {"save_dirs": save_dirs, "pred_frames": np.stack(frames, axis=0)}

    def prompt_for(self, actions, save_dir, request, index):
        return prompt_for(self.task_type, actions)

    def _imagine(self, call, prompt, image, save_dir, requested_name):
        binding, endpoint = self.model.binding, self.model.endpoint
        request = Request(
            id=stable_hash([self.case.id, call, prompt, digest_file(image), self.parameters])[:24],
            case_id=self.case.id,
            endpoint=endpoint.id,
            inputs={binding.inputs["image"]: Artifact.file("core.image", image),
                    binding.inputs["prompt"]: Artifact.value("core.text", prompt)},
            outputs=tuple(dict.fromkeys(binding.outputs.values())),
            parameters=self.parameters,
        )
        started = time.monotonic()
        bundle = self.model.invoke(request)
        video = bundle.outputs[binding.outputs["video"]]
        decoded = read_video_frames(video.uri)
        import numpy as np

        frames = np.stack([resize_frame(frame, self.frame_size)
                           for frame in sample_frames(decoded, self.frame_count)], axis=0)
        # What the model reports about itself; the run's provenance holds its full identity.
        identity = {key: bundle.provenance[key] for key in ("model", "version", "checkpoint")
                    if key in bundle.provenance}
        if self.model_identity is None:
            self.model_identity = identity
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "call": call, "request_id": request.id, "prompt": prompt, "video": video.uri,
                "frames_generated": len(decoded), "seconds": round(time.monotonic() - started, 3),
                "request_model_name": requested_name, "save_dir": save_dir, "model": identity,
            }, ensure_ascii=False) + "\n")
        return frames.transpose(0, 3, 1, 2)  # [T, 3, H, W]


__all__ = ["FRAME_COUNT", "FRAME_SIZE", "WorldModelBridge", "action_phrases", "prompt_for",
           "read_framed", "read_video_frames", "resize_frame", "sample_frames", "write_framed"]
