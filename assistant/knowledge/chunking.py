"""Chunking: ~200 words target size, 15% overlap, boundaries at segments (paragraphs/pages/slides) -- a segment is
never cut in the middle; that matters more than hitting the target size exactly. Exception: a single segment that on
its own is already larger than the target size forms its own (then larger) chunk.

Word count instead of real token counting -- a sensible starting value, not a result (chunk size is to be readjusted
after the first real searches). Readjusted live against real PDFs, twice:
- The original target of 800 words produced chunks of >1500 tokens on real running text -- the embedding server
  refused them with "input too large, current batch size: 512".
- The tokens-per-word ratio varies a lot within one document (~1.9 in normal running text, >2.9 in dense sections
  such as bibliographies with many numbers/DOIs) -- a single target*factor as a hard upper limit therefore wasn't
  reliably enough; some "safe" chunks were still above 512 tokens.
Hence: max_words_hard is a separate, optional parameter, independent of target_words -- default None (no hard split,
unchanged behaviour for everything that only tests the basic chunking rules). knowledge/index.py (the only real production
caller) sets it explicitly to MAX_WORDS_HARD, derived from the worst observed ratio (~3 tokens/word) with a safety
margin. "Never cut in the middle" stays the normal case; this is the exception to the exception, only for
pathological cases (single segments/chunks that are already too large on their own) -- and only when the caller
explicitly asks for it."""
from dataclasses import dataclass

from assistant.knowledge.extraction import Segment

TARGET_WORDS = 200
OVERLAP = 0.15
MAX_WORDS_HARD = 100


@dataclass(frozen=True)
class Chunk:
    text: str
    location: dict


def _word_count(segment: Segment) -> int:
    return len(segment.text.split())


def _split_hard(chunk: "Chunk", max_words_hard: int) -> list["Chunk"]:
    words = chunk.text.split()
    if len(words) <= max_words_hard:
        return [chunk]
    return [
        Chunk(text=" ".join(words[i:i + max_words_hard]), location=chunk.location)
        for i in range(0, len(words), max_words_hard)
    ]


def chunk(
    segments: list[Segment],
    target_words: int = TARGET_WORDS,
    overlap: float = OVERLAP,
    max_words_hard: int | None = None,
) -> list[Chunk]:
    if not segments:
        return []

    chunks: list[Chunk] = []
    current: list[Segment] = []
    current_words = 0

    def close() -> None:
        text = "\n\n".join(s.text for s in current)
        chunks.append(Chunk(text=text, location=current[0].location))

    for segment in segments:
        n = _word_count(segment)
        if current and current_words + n > target_words:
            close()
            overlap_count = max(1, round(len(current) * overlap)) if overlap > 0 else 0
            current = current[-overlap_count:] if overlap_count else []
            current_words = sum(_word_count(s) for s in current)
        current.append(segment)
        current_words += n

    if current:
        close()

    if max_words_hard is None:
        return chunks

    result: list[Chunk] = []
    for c in chunks:
        result.extend(_split_hard(c, max_words_hard))
    return result
