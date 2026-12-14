from ..._shared.choice_scoring import choice_parser
from ..._shared.answer_scoring import choice_accuracy
from .upstream.embspatial import _extract_answer_letter


def score(questions, answers, predictions, options):
    protocol = options.get("choice_score_protocol", "explicit_final_choice_v2")
    parse, source = choice_parser(protocol, _extract_answer_letter)
    result = choice_accuracy(
        "embspatial-bench", questions, answers, predictions, parse, ("relation", "data_source")
    )
    result.update(choice_score_protocol=protocol, choice_extractor_source=source)
    return result
