from ..._shared.answer_scoring import choice_accuracy
from .mmsi_utils import extract


def score(questions, answers, predictions, options):
    protocol = options.get("mmsi_score_protocol", "author_regex_v2")

    def parse(text):
        return extract(text, protocol)

    result = choice_accuracy(
        "mmsi-bench", questions, answers, predictions, parse, ("question_type", "difficulty")
    )
    result.update(
        mmsi_score_protocol=protocol, mmsi_rule_only=True, mmsi_llm_fallback_performed=False
    )
    return result
