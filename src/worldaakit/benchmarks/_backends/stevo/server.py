"""Extract the final answer while retaining the raw reasoning in evidence."""


def final_response(raw):
    if "</think>" in raw:
        if raw.count("</think>") != 1:
            raise ValueError("ambiguous reasoning boundary")
        return raw.split("</think>", 1)[1].strip()
    if "<think>" in raw:
        raise ValueError("unclosed reasoning; no final answer")
    return raw.strip()
