# SPDX-License-Identifier: Apache-2.0
"""Local implementation of PIO S1/S2 normalized bounding-box IoU scoring.

Follows the public PIO evaluation protocol (``xavihart/PIO``,
``code/eval_s1s2.py`` at ``d66274a8c8a9c821524cd4bedc7bb82c4d7bae8f``): 2D axis-aligned
bounding-box IoU between a normalized predicted box and the enclosing box of a COCO-format
ground-truth polygon, normalized by the IoU of an enlarged reference box (``human_error``
margin, default ``0.0``).
"""
from __future__ import annotations

import numpy as np

from ..._shared.answer_scoring import grouped, mean, parsed_json, scoring_inputs


def _box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0.0 else inter / union


def _clamp_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    max_x, max_y = width - 1.0, height - 1.0
    x1 = max(0.0, min(box[0], max_x))
    y1 = max(0.0, min(box[1], max_y))
    x2 = max(x1, max(0.0, min(box[2], max_x)))
    y2 = max(y1, max(0.0, min(box[3], max_y)))
    return (x1, y1, x2, y2)


def _polygon_enclosing_box(polygon) -> tuple[float, float, float, float]:
    pts = np.asarray(polygon[0], dtype=float).reshape(-1, 2)
    return (
        float(np.min(pts[:, 0])),
        float(np.min(pts[:, 1])),
        float(np.max(pts[:, 0])),
        float(np.max(pts[:, 1])),
    )


def normalized_bbox_iou(info: dict, human_error: float = 0.0) -> float:
    if info["type_point"] != "bbx":
        return float(info["score"])
    height, width = int(info["height"]), int(info["width"])
    gt_box = _polygon_enclosing_box(info["polygon"])
    px1, py1, px2, py2 = info["ans"]
    pred_box = _clamp_box((px1 * width, py1 * height, px2 * width, py2 * height), width, height)
    raw_iou = _box_iou(pred_box, gt_box)

    gx1, gy1, gx2, gy2 = gt_box
    ref_box = _clamp_box(
        (
            (gx1 / width - human_error) * width,
            (gy1 / height - human_error) * height,
            (gx2 / width + human_error) * width,
            (gy2 / height + human_error) * height,
        ),
        width,
        height,
    )
    ref_iou = _box_iou(ref_box, gt_box)
    return 0.0 if ref_iou <= 0.0 else raw_iou / ref_iou


def score(questions, answers, predictions, options):
    by_id, output = scoring_inputs("pio", questions, predictions)
    scores = []
    invalid = 0
    for q in questions:
        pred = parsed_json(by_id[q["id"]])
        gt = answers[q["id"]]["answer"]
        if isinstance(pred, dict):
            pred = pred.get("bbox")
        if (
            not isinstance(pred, list)
            or len(pred) != 4
            or (not all((type(x) in (int, float) and 0 <= x <= 1 for x in pred)))
            or (pred[0] > pred[2])
            or (pred[1] > pred[3])
        ):
            scores.append(0.0)
            invalid += 1
            continue
        info = dict(gt, type_point="bbx", ans=pred)
        scores.append(normalized_bbox_iou(info, human_error=0.0))
    output.update(
        mean_iou_normalized=mean(scores),
        by_stage=grouped(questions, scores, "s1_or_s2"),
        by_subclass=grouped(questions, scores, "subclasses"),
        invalid_predictions=invalid,
        protocol="official bbox scorer; normalized coordinates; human_error=0",
    )
    return output
