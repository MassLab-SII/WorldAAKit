# Adapted from PhyGround 222c77403e30f7fa1b663834379cac1d5122fc42 (code Apache-2.0, clarified in 339927784dac).
# Changes: internal imports; only the response parsers are kept; see THIRD-PARTY-NOTICES.md.
"""PhyJudge response parsing."""

from __future__ import annotations

import json
import logging
import re


logger = logging.getLogger(__name__)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_JSON_RE_DOTALL = re.compile(r"\{.*\}", re.DOTALL)

try:
    import json_repair
    _HAS_JSON_REPAIR = True
except ImportError:
    _HAS_JSON_REPAIR = False


def _extract_balanced_json(text: str) -> str | None:
    depth = 0
    start = None
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == '\\' and in_string:
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                return text[start:i + 1]
            if depth < 0:
                depth = 0
    return None


def _try_parse_json(json_str: str) -> dict | None:
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        pass
    if _HAS_JSON_REPAIR:
        try:
            result = json_repair.loads(json_str)
            if isinstance(result, dict):
                logger.info("json_repair recovered truncated JSON")
                return result
        except Exception:
            pass
    return None


def parse_cot_response(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    rationale = ""
    m = _THINK_RE.search(text)
    if m:
        rationale = m.group(1).strip()
    after_think = text[m.end():] if m else text
    json_str = _extract_balanced_json(after_think)
    if not json_str and rationale:
        json_str = _extract_balanced_json(rationale)
    if not json_str:
        json_str = _extract_balanced_json(text)
    if not json_str:
        jm = _JSON_RE_DOTALL.search(text)
        json_str = jm.group() if jm else ""
    return rationale, json_str


def parse_single_general_score(text: str, metric: str) -> tuple[int | None, str]:
    rationale, json_str = parse_cot_response(text)
    if not json_str:
        return None, rationale
    data = _try_parse_json(json_str)
    if data is None:
        return None, rationale
    if not rationale and isinstance(data.get("reasoning"), str):
        rationale = data["reasoning"]
    v = data.get(metric)
    if v is not None and isinstance(v, (int, float)):
        return v, rationale
    numeric_vals = [val for val in data.values() if isinstance(val, (int, float))]
    if len(numeric_vals) == 1:
        return numeric_vals[0], rationale
    return None, rationale
