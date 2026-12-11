"""Where do the figures in a final answer come from? Pure rules, no I/O. Tests: tests/test_grounding.py.

Found live 2026-12-11: asked when a lighthouse was built and how tall it is, the model read an article that didn't say
and answered "1872, about 33 metres" -- both invented, in an answer that named Wikipedia as its source. The job loop
already refuses a "done" whose promised tools didn't run; this adds the same kind of check for figures: every figure
of two or more digits in the answer must appear in the goal, the conversation or a tool result. If not, the loop asks
the model once more (job_runner) -- this never rewrites or blocks an answer by itself.

Deliberately simple: figures are compared as written, with `.`/`,` separators ignored (4.880 = 4,880 = 4880; 52,5 =
52.5). Single digits are left out (counts, list numbers), so are figures inside URLs and file names. A figure the
model computed itself (a sum, an age) counts as ungrounded -- the hint then asks it to compute with a tool or to say
it is an estimate.
"""
from __future__ import annotations

import json
import re
from typing import Iterable, List, Optional

_FIGURE = re.compile(r"\d+(?:[.,]\d+)*")
_LETTER = re.compile(r"[^\W\d_]")


def _texts(source: object) -> Iterable[str]:
    """A tool result is often JSON holding JSON (a summary string with escapes): yield the decoded strings too, so
    `1883\\u20131885` reads as 1883 and 1885."""
    if isinstance(source, str):
        yield source
        try:
            decoded = json.loads(source)
        except (ValueError, RecursionError):
            return
        if not isinstance(decoded, str) or decoded != source:
            yield from _texts(decoded)
    elif isinstance(source, dict):
        for value in source.values():
            yield from _texts(value)
    elif isinstance(source, (list, tuple)):
        for value in source:
            yield from _texts(value)
    elif isinstance(source, (int, float)) and not isinstance(source, bool):
        yield str(source)


def _figures(text: str) -> List[str]:
    out = []
    for token in text.split():
        if "/" in token or (_LETTER.search(token) and re.search(r"\d", token)):
            continue                      # a URL, a path, a file name, a code like B2 -- not a stated figure
        out.extend(m.group(0) for m in _FIGURE.finditer(token))
    return out


def _key(figure: str) -> str:
    return re.sub(r"[.,]", "", figure).lstrip("0") or "0"


def ungrounded_figures(answer: Optional[str], sources: Iterable[object]) -> List[str]:
    """Figures (2+ digits) in `answer` that appear in none of `sources`, each once, in the order written."""
    if not answer:
        return []
    known = set()
    for source in sources:
        for text in _texts(source):
            known.update(_key(f) for f in _FIGURE.findall(text))
    missing, seen = [], set()
    for figure in _figures(answer):
        key = _key(figure)
        if len(re.sub(r"\D", "", figure)) < 2 or key in known or key in seen:
            continue
        seen.add(key)
        missing.append(figure)
    return missing
