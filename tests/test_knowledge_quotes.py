from assistant.knowledge.index import DocChunk
from assistant.knowledge.quotes import Quote, normalize, verify_quotes


def _chunk(chunk_id: str, text: str) -> DocChunk:
    return DocChunk(
        id=chunk_id, file_id="f1", ordinal=0, text=text, location={},
        embedding=None, embedding_model="m",
    )


def test_verbatim_quote_is_accepted():
    chunk = _chunk("c1", "Awareness is not a state but a practice.")
    quotes = [Quote(chunk_id="c1", text="Awareness is not a state")]

    verified = verify_quotes(quotes, {"c1": chunk})

    assert [q.text for q in verified] == ["Awareness is not a state"]


def test_paraphrased_quote_is_discarded():
    chunk = _chunk("c1", "Awareness is not a state but a practice.")
    quotes = [
        Quote(chunk_id="c1", text="Awareness is not a state"),
        Quote(chunk_id="c1", text="Awareness is more of a process"),
    ]

    verified = verify_quotes(quotes, {"c1": chunk})

    assert [q.text for q in verified] == ["Awareness is not a state"]


def test_quote_with_unknown_chunk_id_is_discarded():
    quotes = [Quote(chunk_id="does-not-exist", text="x")]

    verified = verify_quotes(quotes, {})

    assert verified == []


def test_normalize_unifies_whitespace():
    assert normalize("A   text\nwith\twhitespace") == normalize("A text with whitespace")


def test_normalize_unifies_quotation_marks():
    assert normalize("„quote“") == normalize('"quote"')


def test_normalize_unifies_dashes():
    assert normalize("one – two") == normalize("one - two")


def test_quote_with_typographic_quotation_marks_is_still_recognized():
    chunk = _chunk("c1", "He said: „That is true.“")
    quotes = [Quote(chunk_id="c1", text='"That is true."')]

    verified = verify_quotes(quotes, {"c1": chunk})

    assert len(verified) == 1


def test_quote_with_different_line_break_is_still_recognized():
    chunk = _chunk("c1", "First sentence.\nSecond sentence.")
    quotes = [Quote(chunk_id="c1", text="First sentence. Second sentence.")]

    verified = verify_quotes(quotes, {"c1": chunk})

    assert len(verified) == 1
