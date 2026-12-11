import numpy as np
import pytest

from assistant.knowledge import index as index_module


def _txt_file(storage, project, text: str, name: str = "doc.txt"):
    return storage.new_file(
        project.id, path="", name=name, content=text.encode("utf-8"), origin="upload", mime="text/plain"
    )


async def test_index_file_stores_chunks_with_embeddings(conn, storage, project, fake_media):
    file = _txt_file(storage, project, "First paragraph.\n\nSecond paragraph.")

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert len(chunks) == 1
    assert chunks[0].file_id == file.id
    assert chunks[0].embedding_model == "bge-m3-Q8_0.gguf"
    assert len(chunks[0].embedding) == 1024


async def test_index_file_sets_indexed_at(conn, storage, project, fake_media):
    file = _txt_file(storage, project, "Text.")
    assert file.indexed_at is None

    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    row = conn.execute("SELECT indexed_at FROM files WHERE id = ?", (file.id,)).fetchone()
    assert row["indexed_at"] is not None


async def test_index_file_is_searchable_in_fts5(conn, storage, project, fake_media):
    file = _txt_file(storage, project, "A runestone is an inscribed memorial stone.")

    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_index_file_accepts_docx(conn, storage, project, fake_media):
    import io

    import docx

    document = docx.Document()
    document.add_paragraph("A runestone is an inscribed memorial stone.")
    buffer = io.BytesIO()
    document.save(buffer)
    file = storage.new_file(
        project.id, path="", name="a.docx", content=buffer.getvalue(), origin="upload",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert len(chunks) == 1
    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_index_file_accepts_epub(conn, storage, project, fake_media):
    import io

    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("test-id")
    book.set_title("Test book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter 1", file_name="chapter_1.xhtml", lang="en")
    chapter.content = "<html><body><p>A runestone is an inscribed memorial stone.</p></body></html>"
    book.add_item(chapter)
    book.toc = (epub.Link("chapter_1.xhtml", "Chapter 1", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    buffer = io.BytesIO()
    epub.write_epub(buffer, book)
    file = storage.new_file(
        project.id, path="", name="a.epub", content=buffer.getvalue(), origin="upload",
        mime="application/epub+zip",
    )

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert len(chunks) == 1
    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_index_file_transcribes_audio_automatically(conn, storage, project, fake_media):
    # An owner's request: an uploaded audio file should be as searchable/summarizable as a document, without the
    # model first having to call media.transcribe explicitly. The gateway sniffs the real byte content (no local
    # ffmpeg needed), so the raw file bytes go straight to transcribe.
    fake_media.stt_answer = "A runestone is an inscribed memorial stone."
    file = storage.new_file(
        project.id, path="", name="recording.ogg", content=b"fake-ogg-bytes",
        origin="upload", mime="application/ogg",
    )

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert len(chunks) == 1
    name, arguments = fake_media.calls[0]
    assert name == "transcribe"
    assert arguments["audio"] == b"fake-ogg-bytes"
    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_index_file_transcribes_video_automatically(conn, storage, project, fake_media):
    # The same code path as audio -- the gateway extracts the sound track from a video container itself (byte
    # content sniffing, not the file extension), no separate local extraction step needed.
    fake_media.stt_answer = "A talk about runestones."
    file = storage.new_file(
        project.id, path="", name="talk.mp4", content=b"fake-mp4-bytes",
        origin="upload", mime="video/mp4",
    )

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert len(chunks) == 1
    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestones'"
    ).fetchall()
    assert len(hits) == 1


async def test_index_file_stores_canonical_transcript(conn, storage, project, fake_media):
    fake_media.stt_answer = "A runestone is an inscribed memorial stone."
    file = storage.new_file(
        project.id, path="", name="recording.ogg", content=b"fake-bytes", origin="upload", mime="application/ogg",
    )

    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    updated = storage.get_file(file.id)
    assert updated.transcript == "A runestone is an inscribed memorial stone."


async def test_update_transcript_stores_corrected_text(conn, storage, project, fake_media):
    fake_media.stt_answer = "Misheard words in the original transcript."
    file = storage.new_file(
        project.id, path="", name="recording.ogg", content=b"fake-bytes", origin="upload", mime="application/ogg",
    )
    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    updated = await index_module.update_transcript(
        conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf",
        text="Corrected text in the transcript.",
    )

    assert updated.transcript == "Corrected text in the transcript."


async def test_update_transcript_replaces_chunks_for_search(conn, storage, project, fake_media):
    fake_media.stt_answer = "A runestone is an inscribed memorial stone."
    file = storage.new_file(
        project.id, path="", name="recording.ogg", content=b"fake-bytes", origin="upload", mime="application/ogg",
    )
    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    await index_module.update_transcript(
        conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf",
        text="A barrow is a Bronze Age burial site.",
    )

    old = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    new = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'barrow'"
    ).fetchall()
    assert old == []
    assert len(new) == 1


async def test_update_transcript_refuses_non_audio_video(conn, storage, project, fake_media):
    file = _txt_file(storage, project, "Text.")

    with pytest.raises(ValueError):
        await index_module.update_transcript(
            conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf", text="Whatever.",
        )


async def test_index_file_audio_without_transcript_creates_no_chunks(conn, storage, project, fake_media):
    fake_media.stt_answer = "   "  # whitespace only -- e.g. a silent recording
    file = storage.new_file(
        project.id, path="", name="silence.ogg", content=b"fake-bytes", origin="upload", mime="application/ogg"
    )

    chunks = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    assert chunks == []


async def test_index_file_unknown_mime_raises(conn, storage, project, fake_media):
    file = storage.new_file(
        project.id, path="", name="a.xyz", content=b"...", origin="upload", mime="application/x-anything"
    )
    with pytest.raises(ValueError):
        await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")


async def test_indexing_again_replaces_old_chunks(conn, storage, project, fake_media):
    file = _txt_file(storage, project, "Paragraph one.\n\nParagraph two.")
    await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    second = await index_module.index_file(conn, storage, fake_media, file, embed_model="bge-m3-Q8_0.gguf")

    all_rows = conn.execute("SELECT id FROM doc_chunks WHERE file_id = ?", (file.id,)).fetchall()
    assert len(all_rows) == len(second)
    fts_all = conn.execute("SELECT chunk_id FROM doc_chunks_fts").fetchall()
    assert len(fts_all) == len(second)


def test_save_chunk_and_get_keeps_embedding(conn, storage, project):
    file = _txt_file(storage, project, "x")
    vector = [0.1, 0.2, 0.3]
    saved = index_module.save_chunk(
        conn, file.id, ordinal=0, text="Test text", location={"page": 1},
        embedding=vector, embedding_model="bge-m3-Q8_0.gguf",
    )

    loaded = index_module.get_chunk(conn, saved.id)

    assert loaded.text == "Test text"
    assert loaded.location == {"page": 1}
    assert np.allclose(loaded.embedding, vector)
    assert loaded.embedding_model == "bge-m3-Q8_0.gguf"


def test_chunks_for_file_ordered_by_ordinal(conn, storage, project):
    file = _txt_file(storage, project, "x")
    index_module.save_chunk(conn, file.id, ordinal=1, text="b", location={}, embedding=[0.0], embedding_model="m")
    index_module.save_chunk(conn, file.id, ordinal=0, text="a", location={}, embedding=[0.0], embedding_model="m")

    chunks = index_module.chunks_for_file(conn, file.id)

    assert [c.text for c in chunks] == ["a", "b"]
