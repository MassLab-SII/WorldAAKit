from __future__ import annotations

import re
from typing import Any


PARSER_VERSION = "strict-prefix-v2"
PREFIX_RE = re.compile(r"^\s*([A-D])(?=$|[\s.)\]:,\-])", re.IGNORECASE)
AMBIGUOUS_RE = re.compile(
    r"^\s*([A-D])(?:\s+(?:or\s+)?|\s*[/,]\s*)([A-D])(?=$|[\s.)\]:,\-])", re.IGNORECASE
)


def parse_choice(raw_output: Any) -> dict[str, str | None]:
    if raw_output is None:
        return {
            "parsed_choice": None,
            "parser_version": PARSER_VERSION,
            "parse_status": "invalid",
        }
    output = str(raw_output)
    ambiguous = AMBIGUOUS_RE.match(output)
    if ambiguous and ambiguous.group(1).upper() != ambiguous.group(2).upper():
        return {
            "parsed_choice": None,
            "parser_version": PARSER_VERSION,
            "parse_status": "ambiguous",
        }
    match = PREFIX_RE.match(output)
    if not match:
        return {
            "parsed_choice": None,
            "parser_version": PARSER_VERSION,
            "parse_status": "invalid",
        }
    return {
        "parsed_choice": match.group(1).upper(),
        "parser_version": PARSER_VERSION,
        "parse_status": "valid",
    }
