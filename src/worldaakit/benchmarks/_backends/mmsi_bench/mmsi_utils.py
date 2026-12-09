"""MMSI public answer-extraction protocol, reused from the existing runner."""
from functools import lru_cache
import re
from typing import Any

def repo_extract(raw: Any) -> str | None:
    if raw is None:
        return None
    value = str(raw)
    match = re.search(r"``([^`]*)``", value)
    if match:
        value = match.group(1)
    match = re.search(r"`([^`]*)`", value)
    if match:
        value = match.group(1)
    match = re.search(r"\b[A-D]\b(?!\s[a-zA-Z])", value)
    return match.group(0) if match else None


SCORE_PROTOCOLS = ('legacy_author_regex_v1', 'author_regex_v2', 'nvidia_release_rule_v1')


def author_extract_v2(raw: Any) -> str | None:
    """Pinned author README regex, including braces; no external LLM fallback."""
    if raw is None:
        return None
    value = str(raw)
    for pattern in (r'``([^`]*)``', r'`([^`]*)`', r'\{([^}]*)\}'):
        match = re.search(pattern, value)
        if match:
            value = match.group(1)
    match = re.search(r'\b[A-D]\b(?!\s[a-zA-Z])', value)
    return match.group(0) if match else None


def _load_nvidia_matcher():
    from ..._shared.nvidia_mcq_extract import can_match_option
    return can_match_option


# Load only when explicitly selected; the legacy and author paths stay independent.
_nvidia_matcher = lru_cache(maxsize=1)(_load_nvidia_matcher)


def extract(raw: Any, protocol: str = 'legacy_author_regex_v1') -> str | None:
    if protocol == 'legacy_author_regex_v1':
        return repo_extract(raw)
    if protocol == 'author_regex_v2':
        return author_extract_v2(raw)
    if protocol == 'nvidia_release_rule_v1':
        result = _nvidia_matcher()(raw)
        return result if result is not False else None
    raise ValueError('Unknown MMSI scoring protocol: ' + str(protocol))
