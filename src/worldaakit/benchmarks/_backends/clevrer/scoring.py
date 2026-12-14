from collections import defaultdict

from ..._shared.answer_scoring import parsed_json, scoring_inputs
from .clevrer_repro.scoring import score_records


def score(questions, answers, predictions, options):
    by_id, output = scoring_inputs("clevrer", questions, predictions)
    scenes = defaultdict(list)
    records = []
    invalid = 0
    for q in questions:
        typ = q["metadata"]["question_type"]
        gt = answers[q["id"]]["answer"]
        pred = by_id[q["id"]]
        scene = q["metadata"]["scene_index"]
        qid = q["metadata"]["question_id"]
        item = dict(question_id=qid, question_type=typ)
        if isinstance(gt, dict):
            pred = parsed_json(pred)
            if not isinstance(pred, dict):
                pred = {}
                invalid += 1
            item["choices"] = [dict(choice_id=int(k), answer=v) for k, v in gt.items()]
            for k in gt:
                records.append(
                    dict(
                        scene_index=scene,
                        question_id=qid,
                        choice_id=int(k),
                        parsed_answer=str(pred.get(k, "")).strip().lower(),
                    )
                )
        else:
            item["answer"] = gt
            records.append(
                dict(
                    scene_index=scene,
                    question_id=qid,
                    choice_id=None,
                    parsed_answer=str(pred).strip().lower(),
                )
            )
        scenes[scene].append(item)
    metrics = score_records([dict(scene_index=k, questions=v) for k, v in scenes.items()], records)
    output.update(
        metrics=metrics,
        invalid_json_responses=invalid,
        scope="train or validation only; unanswered test excluded",
    )
    return output
