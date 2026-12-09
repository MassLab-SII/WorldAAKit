# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
"""Model input composition from the pinned Cosmos3 action recipe.

Matches closed_loop_eval at f44bc4775e74 and 0c60e9800886 without importing
its simulation code. The model receives agentview then wrist RGB frames.
"""

import base64
import io

import numpy as np
from PIL import Image


def encode_images(images):
    resized = []
    for image in images:
        if image.dtype != np.uint8:
            image = (image * 255.0).round().astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        frame = Image.fromarray(image)
        if frame.size != (256, 256):
            frame = frame.resize((256, 256), resample=Image.Resampling.BILINEAR)
        resized.append(np.array(frame))
    buffer = io.BytesIO()
    Image.fromarray(np.concatenate(resized, axis=1)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def augment_prompt(prompt):
    for sentence in (
        "This video contains concatenated views from multiple camera perspectives.",
        "The left half shows the third-person view; the right half shows the wrist-mounted camera.",
    ):
        if sentence in prompt:
            continue
        prompt = prompt.rstrip()
        separator = " " if prompt.endswith(".") else ". "
        prompt = prompt + separator + sentence if prompt else sentence
    return prompt
