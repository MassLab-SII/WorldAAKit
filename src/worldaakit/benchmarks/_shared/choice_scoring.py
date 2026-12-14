"""Versioned readout of a declared final MCQ choice, without inspecting ground truth."""

from .answer_scoring import final_answer
from .nvidia_mcq_extract import can_match_option

SCORE_PROTOCOLS = ("legacy_upstream_v1", "explicit_final_choice_v2")


def explicit_final_choice(raw):
    # Never recover an option from an unfinished thinking draft. Model backends
    # normally pass the already isolated final segment; this guards direct use.
    if raw is None:
        return ""
    text = final_answer(raw)
    if not text:
        return ""
    result = can_match_option(text)
    return result if result is not False else ""


def choice_parser(protocol, upstream):
    if protocol == "explicit_final_choice_v2":
        return explicit_final_choice, "NVIDIA published MCQ rule with strict final-answer boundary"
    if protocol == "legacy_upstream_v1":
        return upstream, "benchmark upstream first-character parser"
    raise ValueError("Unknown choice scoring protocol: " + str(protocol))
