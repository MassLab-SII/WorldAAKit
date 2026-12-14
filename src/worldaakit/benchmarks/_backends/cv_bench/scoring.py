from ..._shared.choice_scoring import choice_parser
from ..._shared.answer_scoring import choice_accuracy
from .upstream.cv_bench import _extract_answer_letter


def score(questions, answers, predictions, options):
    protocol = options.get("choice_score_protocol", "explicit_final_choice_v2")
    parse, source = choice_parser(protocol, _extract_answer_letter)
    result = choice_accuracy(
        "cv-bench", questions, answers, predictions, parse, ("type", "task", "source")
    )
    result.update(choice_score_protocol=protocol, choice_extractor_source=source)
    groups = result["by_source"]
    result["official_combined_accuracy"] = (
        (groups["ADE20K"]["score"] + groups["COCO"]["score"]) / 4 + groups["Omni3D"]["score"] / 2
        if {"ADE20K", "COCO", "Omni3D"} <= groups.keys()
        else None
    )
    return result
