from ..._shared.answer_scoring import scoring_inputs
from .repro.scoring import score_records


def score(questions, answers, predictions, options):
    by_id, output = scoring_inputs("physbench", questions, predictions)
    truth = {str(x["idx"]): x for x in [answers[q["id"]]["record"] for q in questions]}
    metrics = score_records(
        [{"sample_id": q["id"], "raw_output": by_id[q["id"]]} for q in questions],
        [truth[q["id"]] for q in questions],
    )
    output.update(
        metrics=metrics,
        scope="official public subset after excluding 24 defective-label questions; not full-10002 paper comparison",
    )
    return output
