# SPDX-License-Identifier: Apache-2.0
"""Local SIFT + RANSAC epipolar consistency scorer for VBench2 Multi-View Consistency.

Follows the two-view geometric consistency protocol introduced by Xuanyi Li
(``meteorshowers/Sora-Generates-Videos-with-Stunning-Geometrical-Consistency`` /
``SoraGeoEvaluate``, as integrated in ``Vchitect/VBench@fd18b3d0``): 854x480 resize,
40,000-keypoint SIFT + FLANN 2-NN matching with Lowe's 0.85 ratio test, and OpenCV RANSAC
fundamental-matrix inlier counting normalized by 750.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


_TARGET_SIZE = (854, 480)
_SIFT_FEATURES = 40000
_LOWE_RATIO = 0.85
_RANSAC_THRESHOLD = 3
_MAX_INLIERS = 750


def _decode_bgr_frames(video_path: str) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(video_path)
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from video: {video_path}")
    return frames


def _ransac_inlier_count(left_bgr: np.ndarray, right_bgr: np.ndarray) -> float:
    img1 = cv2.resize(left_bgr, _TARGET_SIZE)
    img2 = cv2.resize(right_bgr, _TARGET_SIZE)
    sift = cv2.SIFT_create(_SIFT_FEATURES)
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0.0

    matches = cv2.FlannBasedMatcher().knnMatch(des1, des2, k=2)
    good = [
        pair[0]
        for pair in matches
        if len(pair) == 2 and pair[0].distance < _LOWE_RATIO * pair[1].distance
    ]
    if len(good) < 8:
        return 0.0
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, inliers = cv2.findFundamentalMat(src, dst, cv2.RANSAC, _RANSAC_THRESHOLD)
    if inliers is None:
        return 0.0
    return float(np.sum(inliers))


def evaluate_epipolar_consistency(
    video_path: str,
    skip_frame: int,
    end_frame: int,
    flow: float,
    fps: float,
) -> float:
    if (
        flow == -1
        or not math.isfinite(flow)
        or flow <= 0
        or not math.isfinite(fps)
        or fps <= 0
    ):
        return -1
    interval = int(40 / ((flow / 10.0) * max(1, round(fps / 8.0))))
    if interval < 1:
        return -1
    stride = int((end_frame - 1 - interval) / interval)
    if stride < 1:
        return -1

    frames = _decode_bgr_frames(video_path)
    effective_end = min(end_frame, len(frames))
    limit = effective_end if skip_frame == -1 else min(skip_frame, effective_end)
    pairs = [
        (frames[i], frames[i + interval])
        for i in range(0, effective_end, stride)
        if i + interval <= effective_end - 1 and i <= limit
    ]
    if len(pairs) <= 1:
        return -1

    counts = [_ransac_inlier_count(left, right) for left, right in pairs]
    return float(np.clip(np.mean(counts), 0.0, _MAX_INLIERS) / _MAX_INLIERS)
