"""Seedance first-frame encoding for native and gateway video requests."""
import base64
import io
import math
import mimetypes
from pathlib import Path


def image_url(artifact, *, resize=True):
    from PIL import Image

    value = artifact.uri if artifact.uri is not None else artifact.data
    if not isinstance(value, str):
        raise ValueError(
            "Seedance i2v requires an image file, HTTPS URL or data URL"
        )
    if value.startswith("https://"):
        return value, {}
    if value.startswith("data:image/"):
        header, separator, encoded = value.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("Seedance reference data URL must use base64")
        mime = header[5:-7]
        content = base64.b64decode(encoded, validate=True)
    else:
        path = Path(value).expanduser()
        mime = artifact.mime_type or mimetypes.guess_type(path.name)[0]
        if path.stat().st_size > 30 * 1024 * 1024:
            raise ValueError("Seedance reference image exceeds 30 MiB")
        content = path.read_bytes()
    if not mime or not mime.startswith("image/"):
        raise ValueError("Unsupported Seedance reference image type")
    if len(content) > 30 * 1024 * 1024:
        raise ValueError("Seedance reference image exceeds 30 MiB")
    with Image.open(io.BytesIO(content)) as image:
        width, height = image.size
        if not 0.4 <= width / height <= 2.5 or max(width, height) > 6000:
            raise ValueError("Seedance reference image requires aspect ratio [0.4, 2.5] and dimensions <= 6000 px")
        # An integer scale preserves the aspect ratio exactly, without cropping.
        scale = max(1, math.ceil(300 / min(width, height))) if resize else 1
        size = (width * scale, height * scale)
        if scale > 1:
            mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
            resized = image.convert(mode).resize(size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG")
            content, mime = buffer.getvalue(), "image/png"
    return (
        f"data:{mime};base64," + base64.b64encode(content).decode(),
        {"original_size": [width, height], "submitted_size": list(size),
         "resampling": "lanczos" if scale > 1 else None},
    )
