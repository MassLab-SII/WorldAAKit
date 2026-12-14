import hashlib

import pandas as pd

from ..._shared.answer_scoring import mean, scoring_inputs
from .vmmev2.scoring import official_extract, score_records


def score(questions, answers, predictions, options):
    by_id, output = scoring_inputs("video-mme-v2", questions, predictions)
    df = pd.DataFrame([answers[q["id"]]["record"] for q in questions])
    df = df[df["question_id"].astype(str).isin(by_id)].copy()
    if any((len(g) != 4 for _, g in df.groupby("video_id"))):
        output.update(
            question_accuracy=100
            * mean(
                [official_extract(by_id[q["id"]]) == answers[q["id"]]["answer"] for q in questions]
            ),
            group_score=None,
            note="Partial prediction selection contains incomplete four-question groups; no official group score.",
        )
    else:
        manifest = {
            "question_ids": df["question_id"].astype(str).tolist(),
            "selection_id": "full"
            if len(df) == 3200
            else "qa-subset-"
            + hashlib.sha256("\n".join(df["question_id"].astype(str)).encode()).hexdigest()[:12],
            "selection_sha256": hashlib.sha256(
                "\n".join(df["question_id"].astype(str)).encode()
            ).hexdigest(),
        }
        _, metrics = score_records(
            df,
            [{"question_id": q["id"], "raw_output": by_id[q["id"]]} for q in questions],
            manifest,
        )
        output.update(metrics=metrics)
    return output
