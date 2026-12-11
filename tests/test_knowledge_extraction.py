import io

import pytest

from assistant.knowledge import extraction


def _test_pdf_bytes(page_texts: list[str]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for text in page_texts:
            fig, ax = plt.subplots()
            ax.axis("off")
            ax.text(0.05, 0.5, text, fontsize=12)
            pdf.savefig(fig)
            plt.close(fig)
    return buffer.getvalue()


def test_extract_pdf_returns_one_segment_per_page():
    pdf = _test_pdf_bytes(["First page content", "Second page content"])

    segments = extraction.extract(pdf, mime="application/pdf")

    assert len(segments) == 2
    assert segments[0].location == {"page": 1}
    assert "First page" in segments[0].text
    assert segments[1].location == {"page": 2}
    assert "Second page" in segments[1].text


def test_extract_pdf_skips_empty_pages():
    pdf = _test_pdf_bytes(["Text here", ""])

    segments = extraction.extract(pdf, mime="application/pdf")

    assert len(segments) == 1
    assert segments[0].location == {"page": 1}


def test_repair_ligature_gaps_replaces_replacement_character_with_f():
    # Found live: pypdf.extract_text() reliably lost the glyph "f" on certain pages of a real PDF (a ToUnicode CMap
    # gap in an embedded font subset) -- U+FFFD practically never occurs in real running text, every observed
    # occurrence was provably a lost "f".
    broken = "Scienti�ic e��ective sel�-help �or o��ice sta��"
    expected = "Scientific effective self-help for office staff"

    assert extraction._repair_ligature_gaps(broken) == expected


def test_extract_pdf_repairs_ligature_gaps_in_page_text(monkeypatch):
    # Integration test: the repair must actually take effect in _extract_pdf, not only exist as a separate function.
    class _FakePage:
        def extract_text(self):
            return "An example �or a debate on e��ects"

    class _FakeReader:
        def __init__(self, *args, **kwargs):
            self.pages = [_FakePage()]

    monkeypatch.setattr(extraction.pypdf, "PdfReader", _FakeReader)

    segments = extraction.extract(b"fake-pdf-bytes", mime="application/pdf")

    assert len(segments) == 1
    assert "�" not in segments[0].text
    assert "An example for a debate on effects" == segments[0].text


def test_extract_text_splits_into_paragraphs():
    content = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.".encode("utf-8")

    segments = extraction.extract(content, mime="text/plain")

    assert [s.text for s in segments] == ["First paragraph.", "Second paragraph.", "Third paragraph."]
    assert [s.location for s in segments] == [{"paragraph": 1}, {"paragraph": 2}, {"paragraph": 3}]


def test_extract_text_skips_empty_paragraphs():
    content = "First paragraph.\n\n\n\nSecond paragraph.".encode("utf-8")

    segments = extraction.extract(content, mime="text/plain")

    assert [s.text for s in segments] == ["First paragraph.", "Second paragraph."]


def test_extract_markdown_works_like_text():
    content = "# Title\n\nA paragraph with **Markdown**.".encode("utf-8")

    segments = extraction.extract(content, mime="text/markdown")

    assert len(segments) == 2


def test_extract_unknown_mime_raises():
    with pytest.raises(ValueError):
        extraction.extract(b"...", mime="application/x-anything")


def _test_docx_bytes(paragraphs: list[str]) -> bytes:
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_extract_docx_returns_one_segment_per_paragraph():
    docx_bytes = _test_docx_bytes(["First paragraph.", "Second paragraph."])

    segments = extraction.extract(docx_bytes, mime=_DOCX_MIME)

    assert [s.text for s in segments] == ["First paragraph.", "Second paragraph."]
    assert [s.location for s in segments] == [{"paragraph": 1}, {"paragraph": 2}]


def test_extract_docx_skips_empty_paragraphs():
    docx_bytes = _test_docx_bytes(["Text here", "", "  ", "More text"])

    segments = extraction.extract(docx_bytes, mime=_DOCX_MIME)

    assert [s.text for s in segments] == ["Text here", "More text"]


def _test_odt_bytes(paragraphs: list[str]) -> bytes:
    from odf.opendocument import OpenDocumentText
    from odf.text import P

    document = OpenDocumentText()
    for text in paragraphs:
        p = P(text=text)
        document.text.addElement(p)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


_ODT_MIME = "application/vnd.oasis.opendocument.text"


def test_extract_odt_returns_one_segment_per_paragraph():
    odt_bytes = _test_odt_bytes(["First paragraph.", "Second paragraph."])

    segments = extraction.extract(odt_bytes, mime=_ODT_MIME)

    assert [s.text for s in segments] == ["First paragraph.", "Second paragraph."]
    assert [s.location for s in segments] == [{"paragraph": 1}, {"paragraph": 2}]


def test_extract_odt_skips_empty_paragraphs():
    odt_bytes = _test_odt_bytes(["Text here", "", "More text"])

    segments = extraction.extract(odt_bytes, mime=_ODT_MIME)

    assert [s.text for s in segments] == ["Text here", "More text"]


def _test_pptx_bytes(slide_texts: list[str]) -> bytes:
    import pptx

    presentation = pptx.Presentation()
    layout = presentation.slide_layouts[1]
    for text in slide_texts:
        slide = presentation.slides.add_slide(layout)
        slide.shapes.title.text = text
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def test_extract_pptx_returns_one_segment_per_slide():
    pptx_bytes = _test_pptx_bytes(["First slide", "Second slide"])

    segments = extraction.extract(pptx_bytes, mime=_PPTX_MIME)

    assert len(segments) == 2
    assert segments[0].location == {"slide": 1}
    assert "First slide" in segments[0].text
    assert segments[1].location == {"slide": 2}
    assert "Second slide" in segments[1].text


def _test_epub_bytes(chapter_texts: list[str]) -> bytes:
    import ebooklib  # noqa: F401
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("test-id")
    book.set_title("Test book")
    book.set_language("en")

    chapters = []
    for i, text in enumerate(chapter_texts, start=1):
        c = epub.EpubHtml(title=f"Chapter {i}", file_name=f"chapter_{i}.xhtml", lang="en")
        c.content = f"<html><body><p>{text}</p></body></html>"
        book.add_item(c)
        chapters.append(c)

    book.toc = tuple(epub.Link(c.file_name, c.title, f"c{i}") for i, c in enumerate(chapters, start=1))
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapters]

    buffer = io.BytesIO()
    epub.write_epub(buffer, book)
    return buffer.getvalue()


_EPUB_MIME = "application/epub+zip"


def test_extract_epub_returns_one_segment_per_chapter():
    epub_bytes = _test_epub_bytes(["First chapter text.", "Second chapter text."])

    segments = extraction.extract(epub_bytes, mime=_EPUB_MIME)

    assert len(segments) == 2
    assert segments[0].location == {"chapter": 1}
    assert "First chapter text." in segments[0].text
    assert segments[1].location == {"chapter": 2}
    assert "Second chapter text." in segments[1].text


def test_extract_epub_skips_empty_chapters():
    epub_bytes = _test_epub_bytes(["Text here", ""])

    segments = extraction.extract(epub_bytes, mime=_EPUB_MIME)

    assert len(segments) == 1
    assert segments[0].location == {"chapter": 1}


def test_extract_epub_skips_navigation_document():
    epub_bytes = _test_epub_bytes(["Only chapter."])

    segments = extraction.extract(epub_bytes, mime=_EPUB_MIME)

    # The navigation (nav.xhtml, which contains among other things the chapter title as link text) must not slip
    # through as a segment of its own -- otherwise a one-chapter book would give two segments instead of one.
    assert len(segments) == 1


def test_extract_pptx_skips_empty_slides():
    import pptx

    presentation = pptx.Presentation()
    blank_layout = presentation.slide_layouts[6]  # "Blank"
    presentation.slides.add_slide(blank_layout)
    full_layout = presentation.slide_layouts[1]
    slide = presentation.slides.add_slide(full_layout)
    slide.shapes.title.text = "The only slide with text"
    buffer = io.BytesIO()
    presentation.save(buffer)

    segments = extraction.extract(buffer.getvalue(), mime=_PPTX_MIME)

    assert len(segments) == 1
    assert "The only slide with text" in segments[0].text
