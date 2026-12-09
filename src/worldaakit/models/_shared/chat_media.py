"""Deterministic image transport and endpoint-inclusive video sampling."""

import base64
import io


def image_url(path, max_edge):
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_edge, max_edge))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sample_video(path, frames, max_edge):
    import cv2
    import numpy as np

    if frames <= 0 or max_edge <= 0:
        raise ValueError("video_frames and max_image_edge must be positive")
    cap = (
        cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if hasattr(cv2, "CAP_PROP_N_THREADS")
        else cv2.VideoCapture(str(path))
    )
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or n <= 0:
            raise ValueError(f"Video cannot decode: {path}")
        indices = np.linspace(0, n - 1, frames).astype(int).tolist()
        fps = cap.get(cv2.CAP_PROP_FPS)
        out = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Frame {index} cannot decode: {path}")
            h, w = frame.shape[:2]
            scale = min(1, max_edge / max(h, w))
            frame = (
                cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
                if scale < 1
                else frame
            )
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            assert ok
            out.append(
                (
                    index,
                    index / fps if fps else None,
                    "data:image/jpeg;base64," + base64.b64encode(encoded).decode(),
                )
            )
        return out
    finally:
        cap.release()
