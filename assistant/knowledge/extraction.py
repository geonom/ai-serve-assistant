"""Text extraction from files. PDF and text/Markdown; DOCX/ODT/PPTX (found live: text.summarize and the indexer
refused these formats completely, although many real files are exactly these); EPUB (one segment per chapter, the
navigation document deliberately skipped -- not part of assistant/tools/text.py's full-text summary, e-books are
typically book-length). XLSX/CSV do NOT go through here -- those are tables, not running-text documents; see
table.compute with a file id instead.

PDF via pypdf rather than pymupdf: pypdf is already a (transitive) dependency of this project, pymupdf would have
been an extra one. For plain text extraction without OCR both do equally well."""
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO

import pypdf

_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_ODT_MIME = "application/vnd.oasis.opendocument.text"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_EPUB_MIME = "application/epub+zip"


@dataclass(frozen=True)
class Segment:
    text: str
    location: dict


def extract(content: bytes, mime: str) -> list[Segment]:
    if mime == "application/pdf":
        return _extract_pdf(content)
    if mime in ("text/plain", "text/markdown"):
        return _extract_text(content)
    if mime == _DOCX_MIME:
        return _extract_docx(content)
    if mime == _ODT_MIME:
        return _extract_odt(content)
    if mime == _PPTX_MIME:
        return _extract_pptx(content)
    if mime == _EPUB_MIME:
        return _extract_epub(content)
    raise ValueError(f"Unsupported file type for extraction: {mime!r}")


def _repair_ligature_gaps(text: str) -> str:
    # Found live: pypdf.extract_text() reliably lost the glyph "f" on certain pages of a real PDF -- a gap in the
    # ToUnicode CMap, as happens with certain embedded font subsets (the glyph exists in the font, but without a
    # Unicode mapping). U+FFFD (replacement character) practically never occurs in real running text -- every
    # observed occurrence in that case was provably a lost "f" (alone or as part of an ff/fi/ffi ligature).
    # Best-effort heuristic for this specific, known pattern, no general guarantee for every PDF.
    return text.replace("�", "f")


def _extract_pdf(content: bytes) -> list[Segment]:
    reader = pypdf.PdfReader(BytesIO(content))
    segments = []
    for i, page in enumerate(reader.pages, start=1):
        text = _repair_ligature_gaps((page.extract_text() or "").strip())
        if text:
            segments.append(Segment(text=text, location={"page": i}))
    return segments


def _extract_text(content: bytes) -> list[Segment]:
    text = content.decode("utf-8", errors="replace")
    paragraphs = [p.strip() for p in text.split("\n\n")]
    return [
        Segment(text=p, location={"paragraph": i})
        for i, p in enumerate(paragraphs, start=1)
        if p
    ]


def _extract_docx(content: bytes) -> list[Segment]:
    import docx

    document = docx.Document(BytesIO(content))
    segments = []
    ordinal = 0
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            ordinal += 1
            segments.append(Segment(text=text, location={"paragraph": ordinal}))
    return segments


def _extract_odt(content: bytes) -> list[Segment]:
    from odf import teletype
    from odf.opendocument import load
    from odf.text import P

    document = load(BytesIO(content))
    segments = []
    ordinal = 0
    for paragraph in document.getElementsByType(P):
        text = teletype.extractText(paragraph).strip()
        if text:
            ordinal += 1
            segments.append(Segment(text=text, location={"paragraph": ordinal}))
    return segments


class _VisibleTextExtractor(HTMLParser):
    # EPUB chapters are XHTML (unlike DOCX/ODT/PPTX, which already deliver structured text) -- a plain stdlib
    # parser is enough to pull out the visible text without a new dependency (bs4 or the like). script/style
    # content is dropped.
    _IGNORE = {"script", "style"}

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._ignore_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._IGNORE:
            self._ignore_depth += 1

    def handle_endtag(self, tag):
        if tag in self._IGNORE and self._ignore_depth:
            self._ignore_depth -= 1

    def handle_data(self, data):
        if not self._ignore_depth:
            self._parts.append(data)

    def text(self) -> str:
        return " ".join(" ".join(self._parts).split())


def _extract_epub(content: bytes) -> list[Segment]:
    import ebooklib
    from ebooklib import epub

    book = epub.read_epub(BytesIO(content))
    segments = []
    ordinal = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        if not item.is_chapter():
            continue  # navigation document (nav.xhtml) -- not a real chapter
        parser = _VisibleTextExtractor()
        parser.feed(item.get_content().decode("utf-8", errors="replace"))
        text = parser.text()
        if text:
            ordinal += 1
            segments.append(Segment(text=text, location={"chapter": ordinal}))
    return segments


def _extract_pptx(content: bytes) -> list[Segment]:
    import pptx

    presentation = pptx.Presentation(BytesIO(content))
    segments = []
    for i, slide in enumerate(presentation.slides, start=1):
        texts = [
            shape.text_frame.text.strip()
            for shape in slide.shapes
            if shape.has_text_frame and shape.text_frame.text.strip()
        ]
        if texts:
            segments.append(Segment(text="\n".join(texts), location={"slide": i}))
    return segments
