"""NVIDIA Cosmos MCQ rule extractor; unchanged AST subset of the published source.

Source: NVIDIA/cosmos commit 3e3c6d61dc15d6517c4793beab5ec3894ffa07f1,
evaluation/cosmos3/reasoner/vlmevalkit/vlmeval/dataset/utils/spatial_bench/matching_func.py
Source SHA256: a55c9cbade0e400b331b6b994affbbd3b0fc5556524ee61296f1e0c86df21166
License: OpenMDW-1.1 (retained in repository root THIRD-PARTY-NOTICES.md).
"""

import re

ZW_RE = re.compile("[\\u200b\\u200c\\u200d\\ufeff]")
TAGGED_ANSWER_BLOCK = re.compile(
    "<\\s*answer\\b[^>]*>\\s*([A-Ja-j])(?:\\s*[\\.．:：\\)\\]】、])?.*?<\\s*/\\s*answer\\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)


def can_match_option(
    answer_text: str, choices=None, tail_lines: int = 6, tail_window: int = 800
):
    """
    Extract a single-choice option letter from free-form model output.

    Return:
        - 'A'..'F' (or restricted by `choices`) if a reliable match is found
        - False otherwise

    Procedure (1 → 7):
      1) Dynamic letter set: build allowed letters (default A–F; shrink if `choices` given)
      2) Block-level: <answer>...</answer> with leading letter (A–J allowed here)
      3) Tail anchors: a letter immediately before </answer> or </think> within the tail window
      4) Last-lines (after think-tail): scan last N lines after the last </think> (or <think>)
         - full-line single letter (markdown/brackets allowed)
         - labeled line start "A. ..."/"B) ..."
         - unique inline uppercase token not part of words
      5) Last-lines (global tail): same scan on the last N lines of the whole tail window
      6) Phrase-style conclusion (tail window only), e.g. "final answer: B"
         - capture is UPPERCASE only; use the last occurrence
      7) Global fallback (strict): after removing enumeration lines, accept ONLY one
         unique UPPERCASE standalone token across the entire text
    """
    if not isinstance(answer_text, str):
        return False
    text = ZW_RE.sub("", answer_text.strip())
    if choices:
        letters_sorted = "".join(
            sorted({str(c).strip().upper()[:1] for c in choices if str(c)})
        )
        letters = (
            "".join([ch for ch in "ABCDEFGHIJ" if ch in letters_sorted]) or "ABCDEF"
        )
    else:
        letters = "ABCDEF"
    m_block = TAGGED_ANSWER_BLOCK.search(text)
    if m_block:
        return m_block.group(1).upper()
    tail_block = text[-tail_window:]
    PAT_ANS = re.compile(
        f"(?<![A-Za-z])[\\(\\[\\{{（【]?\\s*([{letters}])\\s*[\\)\\]\\}}）】]?\\s*</\\s*answer\\s*>",
        re.IGNORECASE,
    )
    PAT_THINK = re.compile(
        f"(?<![A-Za-z])[\\(\\[\\{{（【]?\\s*([{letters}])\\s*[\\)\\]\\}}）】]?\\s*</\\s*think\\s*>",
        re.IGNORECASE,
    )
    for pat in (PAT_ANS, PAT_THINK):
        m = pat.search(tail_block)
        if m:
            return m.group(1).upper()
    _PUNC_TIGHT = "\\.,:;!?\\)\\]】》」』，。；、：）】》」』"
    OPTION_LINE_PREFIX = re.compile(
        "^(?:[*_>\\-\\s]*)(?:option|选项)\\s+[A-J]\\s*[:：]", re.IGNORECASE
    )
    MD_SINGLE = re.compile(
        "^\\s*[*_`>（）\\[\\]【】\\(\\)]*\\s*([A-Fa-f])\\s*[*_`（）\\[\\]【】\\(\\)]*\\s*$"
    )
    LINE_START_LABELED = re.compile(
        "^\\s*([A-F])\\s*[\\.．:：\\)\\]】、-]\\s+", re.IGNORECASE
    )
    TOKEN_INLINE = re.compile(
        f"(?<![A-Za-z])[*_`（\\[\\{{\\(]*\\s*([A-F])\\s*[*_`）\\]\\}})]*(?=$|[\\s{_PUNC_TIGHT}])"
    )

    def _pick_from_lines(lines):
        for line in reversed([ln.strip() for ln in lines if ln.strip()]):
            if OPTION_LINE_PREFIX.search(line):
                continue
            m = MD_SINGLE.fullmatch(line)
            if m:
                return m.group(1).upper()
            m = LINE_START_LABELED.match(line)
            if m:
                return m.group(1).upper()
            tokens = [t.upper() for t in TOKEN_INLINE.findall(line)]
            if tokens:
                uniq = sorted(set(tokens))
                if len(uniq) == 1:
                    return uniq[0]
        return None

    if re.search("</\\s*think\\s*>", text, re.IGNORECASE):
        tail_segment = text[
            list(re.finditer("</\\s*think\\s*>", text, re.IGNORECASE))[-1].end() :
        ].strip()
    elif re.search("<\\s*think\\s*>", text, re.IGNORECASE):
        tail_segment = text[
            list(re.finditer("<\\s*think\\s*>", text, re.IGNORECASE))[-1].end() :
        ].strip()
    else:
        tail_segment = text
    pick = _pick_from_lines(tail_segment.splitlines()[-tail_lines:])
    if pick:
        return pick
    pick = _pick_from_lines(text[-tail_window:].splitlines()[-tail_lines:])
    if pick:
        return pick
    PHRASE_AFTER = re.compile(
        f"(?i)(?:final\\s*answer|the\\s*answer\\s*is|answer(?:\\s*is)?|correct\\s*answer|答案|最终答案|结论|所以|因此|我选(?:择)?|选择|选)\\s*[:：>＝=]?\\s*[\\(\\[\\{{（【]?\\s*([{letters}])\\s*[\\)\\]\\}}）】]?(?:\\b|[.)、。])"
    )
    m = PHRASE_AFTER.search(text)
    if m:
        return m.group(1).upper()
    cleaned_lines = []
    for ln in text.splitlines():
        if OPTION_LINE_PREFIX.search(ln):
            continue
        cleaned_lines.append(ln)
    cleaned = "\n".join(cleaned_lines)
    TOKEN_UPPER_GLOBAL = re.compile(
        f"(?<![A-Za-z])[\\(\\[\\{{（【]?\\s*([{letters}])\\s*[\\)\\]\\}}）】]?(?![A-Za-z])"
    )
    tokens = TOKEN_UPPER_GLOBAL.findall(cleaned)
    uniq = sorted(set(tokens))
    if len(uniq) == 1:
        return uniq[0]
    return False
