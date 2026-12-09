"""The previous project's canary32 scene selection, without reading answers."""

import hashlib


def preset(questions):
    ids = list(dict.fromkeys(q["metadata"]["scene_index"] for q in questions))
    if len(ids) != 5000:
        raise ValueError(
            "CLEVRER canary requires the complete validation split (5000 scenes)"
        )
    selected = set()
    for quartile in range(4):
        candidates = ids[quartile * 1250 : (quartile + 1) * 1250]
        ranked = sorted(
            candidates,
            key=lambda scene: hashlib.sha256(
                f"clevrer-v1-val-canary32-v1/{scene}".encode()
            ).digest(),
        )
        selected.update(ranked[:8])
    return [q for q in questions if q["metadata"]["scene_index"] in selected]
