"""Preserve the old reproducibility project's fixed video subsets."""


def preset(questions, name):
    import pandas as pd
    from .vmmev2.data_audit import choose_canary, choose_pilot

    data = pd.DataFrame([dict(q["metadata"], question_id=q["id"]) for q in questions])
    ids = choose_canary(data) if name == "canary" else choose_pilot(data)
    selected = set(map(str, ids))
    return [q for q in questions if str(q["metadata"]["video_id"]) in selected]
