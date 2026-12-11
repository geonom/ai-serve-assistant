"""Verbatim guarantee for quotes: a quote that isn't verbatim (normalized) in its source is discarded. No touching
up, no "roughly". `normalize` only unifies whitespace, quotation marks and dashes -- deliberately no lower-casing,
otherwise an invented "quote" with wrong capitalization would wrongly pass as verbatim."""
import re
from dataclasses import dataclass

from assistant.knowledge.index import DocChunk


@dataclass(frozen=True)
class Quote:
    chunk_id: str
    text: str


_QUOTATION_MARKS = str.maketrans({
    "“": '"', "”": '"', "„": '"',  # “ ” „
    "‘": "'", "’": "'", "‚": "'",  # ‘ ’ ‚
    "–": "-", "—": "-",  # – —
})


def normalize(text: str) -> str:
    text = text.translate(_QUOTATION_MARKS)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def verify_quotes(quotes: list[Quote], chunks: dict[str, DocChunk]) -> list[Quote]:
    verified = []
    for q in quotes:
        source = chunks.get(q.chunk_id)
        if source and normalize(q.text) in normalize(source.text):
            verified.append(q)
    return verified
