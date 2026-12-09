"""Normalize the original CLEVRER question type labels for scoring."""

def base_question_type(question_type: str) -> str:
    for name in ("descriptive", "explanatory", "predictive", "counterfactual"):
        if question_type.startswith(name):
            return name
    raise ValueError(f"unknown question type: {question_type!r}")
