"""Read the declared PIO box representation and convert it to normalized coordinates."""

import ast
import math
import re

from ..._shared.answer_scoring import final_answer, parsed_json


def normalize_bbox(box, space, width, height, scale=(1.0, 1.0), offset=(0.0, 0.0)):
    """Declared units only. Pixel coordinates may be in a resized/padded image."""
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
    ):
        raise ValueError("Expected four finite numeric coordinates")
    if width <= 0 or height <= 0 or min(scale) <= 0:
        raise ValueError("Invalid image geometry")
    if space == "normalized":
        out = list(box)
    elif space == "per_axis_1000":
        out = [v / 1000 for v in box]
    elif space == "pixels":
        out = [
            (v - offset[i % 2]) / scale[i % 2] / (width if i % 2 == 0 else height)
            for i, v in enumerate(box)
        ]
    else:
        raise ValueError("Undeclared coordinate space")
    if any(v < 0 or v > 1 for v in out) or out[0] > out[2] or out[1] > out[3]:
        raise ValueError("Invalid normalized box")
    return out


def declared_bbox_answer(raw, space, width, height):
    """Only complete, declared single-box forms; no unit guessing or GT access."""
    text = final_answer(raw)
    value = parsed_json(text)
    if value is None and space == "per_axis_1000" and not any(c in text for c in "{}"):
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            if re.fullmatch(r"\[\s*(?:<\d+(?:\.\d+)?>\s*){4}\]", text):
                value = [float(v) for v in re.findall(r"<(\d+(?:\.\d+)?)>", text)]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, dict):
        fields = [k for k in ["bbox", "bbox_2d"] if k in value]
        if len(fields) != 1:
            raise ValueError("No unique bounding-box field")
        value = value[fields[0]]
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (list, tuple)) and len(v) == 2 for v in value)
    ):
        value = list(value[0]) + list(value[1])
    if isinstance(value, tuple):
        value = list(value)
    return normalize_bbox(value, space, width, height)
