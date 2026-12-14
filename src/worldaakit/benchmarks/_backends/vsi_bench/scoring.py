from ..._shared.answer_scoring import grouped, scoring_inputs
from .vsi_scoring import RAW_TYPES, aggregate, raw_score


def score(questions, answers, predictions, options):
    by_id, output = scoring_inputs("vsi-bench", questions, predictions)
    vsi_score_protocol = options.get("vsi_score_protocol", "nvidia_source_10pt_le")
    types = {q["metadata"]["question_type"] for q in questions}
    truth = [
        {
            "id": q["id"],
            "ground_truth": answers[q["id"]]["answer"],
            "question_type": q["metadata"]["question_type"],
        }
        for q in questions
    ]
    preds = [{"id": q["id"], "prediction": by_id[q["id"]]} for q in questions]
    if types == RAW_TYPES:
        output["metrics"] = aggregate(truth, preds, score_protocol=vsi_score_protocol)
    else:
        scores = [
            raw_score(
                q["metadata"]["question_type"],
                by_id[q["id"]],
                answers[q["id"]]["answer"],
                vsi_score_protocol,
            )
            for q in questions
        ]
        output.update(
            per_type=grouped(questions, scores, "question_type"),
            official_overall=None,
            note="Task coverage incomplete; no eight-task official macro score.",
        )
    return output
