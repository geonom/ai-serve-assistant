"""Indexing: extraction -> chunking -> embedding -> stored in doc_chunks + FTS5. Sets files.indexed_at when done.
Indexing the same file again replaces its old chunks instead of duplicating them.

Audio/video (an owner's request): transcribed automatically and indexed UNDER THE ORIGINAL file id (no separate
transcript file in storage) -- search hits therefore quote the uploaded audio/video file directly, not a derived
intermediate. Raw bytes go straight to media.transcribe(): the gateway sniffs the real byte content itself (its
audio loading runs through ffmpeg, which doesn't depend on the file extension), so a local extraction step as in
assistant/tools/audio.py is NOT needed here. Complements the explicit media.transcribe tool, doesn't replace it: that
stays the right way to get a standalone, downloadable transcript as a result."""
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from assistant.knowledge import chunking, extraction
from assistant.media_client import MediaClient
from assistant.storage import Storage, StoredFile

AUDIO_VIDEO_MIMES = {
    "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/ogg",
    "application/ogg", "audio/webm", "audio/flac", "audio/x-m4a", "audio/mp4",
    "video/mp4", "video/quicktime", "video/webm", "video/x-matroska",
}

SUPPORTED_MIMES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
    "application/vnd.oasis.opendocument.text",  # .odt
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # .pptx
    "application/epub+zip",  # .epub
    *AUDIO_VIDEO_MIMES,
}


@dataclass(frozen=True)
class DocChunk:
    id: str
    file_id: str
    ordinal: int
    text: str
    location: dict
    embedding: np.ndarray
    embedding_model: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def index_file(
    conn: sqlite3.Connection,
    storage: Storage,
    media: MediaClient,
    file: StoredFile,
    embed_model: str,
) -> list[DocChunk]:
    if file.mime not in SUPPORTED_MIMES:
        raise ValueError(f"No extractor for {file.mime!r}")

    content = storage.read_content(file.id)
    if file.mime in AUDIO_VIDEO_MIMES:
        transcript = (await media.transcribe(content)).strip()
        # Keep it canonical (unsplit) in files.transcript -- the doc_chunks created just below overlap
        # (see chunking.py), so they're no good as the source for display/editing.
        conn.execute("UPDATE files SET transcript = ? WHERE id = ?", (transcript or None, file.id))
        conn.commit()
        segments = (
            [extraction.Segment(text=transcript, location={"transcript": True})]
            if transcript
            else []
        )
    else:
        segments = extraction.extract(content, mime=file.mime)
    chunks = chunking.chunk(segments, max_words_hard=chunking.MAX_WORDS_HARD)

    delete_chunks_for_file(conn, file.id)

    saved = []
    for ordinal, chunk in enumerate(chunks):
        vector = await media.embed(chunk.text)
        saved.append(save_chunk(conn, file.id, ordinal, chunk.text, chunk.location, vector, embed_model))

    conn.execute("UPDATE files SET indexed_at = ? WHERE id = ?", (_now(), file.id))
    conn.commit()
    return saved


async def update_transcript(
    conn: sqlite3.Connection,
    storage: Storage,
    media: MediaClient,
    file: StoredFile,
    embed_model: str,
    text: str,
) -> StoredFile:
    # A person corrects an automatic transcript (e.g. words the STT misheard) -- search hits should quote the
    # corrected version afterwards, not the old one. So re-chunk/re-embed as on the first indexing instead of only
    # overwriting files.transcript.
    if file.mime not in AUDIO_VIDEO_MIMES:
        raise ValueError(f"No transcript for file type {file.mime!r} (audio/video only)")

    text = text.strip()
    conn.execute("UPDATE files SET transcript = ? WHERE id = ?", (text or None, file.id))
    conn.commit()

    segments = [extraction.Segment(text=text, location={"transcript": True})] if text else []
    chunks = chunking.chunk(segments, max_words_hard=chunking.MAX_WORDS_HARD)

    delete_chunks_for_file(conn, file.id)
    for ordinal, chunk in enumerate(chunks):
        vector = await media.embed(chunk.text)
        save_chunk(conn, file.id, ordinal, chunk.text, chunk.location, vector, embed_model)

    conn.execute("UPDATE files SET indexed_at = ? WHERE id = ?", (_now(), file.id))
    conn.commit()
    return storage.get_file(file.id)


def save_chunk(
    conn: sqlite3.Connection,
    file_id: str,
    ordinal: int,
    text: str,
    location: dict,
    embedding: list[float],
    embedding_model: str,
) -> DocChunk:
    chunk_id = uuid.uuid4().hex
    vector = np.array(embedding, dtype=np.float32)
    location_json = json.dumps(location, ensure_ascii=False)
    conn.execute(
        "INSERT INTO doc_chunks (id, file_id, ordinal, text, location_json, embedding, embedding_model) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (chunk_id, file_id, ordinal, text, location_json, vector.tobytes(), embedding_model),
    )
    conn.execute("INSERT INTO doc_chunks_fts (text, chunk_id) VALUES (?, ?)", (text, chunk_id))
    conn.commit()
    return DocChunk(
        id=chunk_id, file_id=file_id, ordinal=ordinal, text=text,
        location=location, embedding=vector, embedding_model=embedding_model,
    )


def _from_row(row: sqlite3.Row) -> DocChunk:
    return DocChunk(
        id=row["id"],
        file_id=row["file_id"],
        ordinal=row["ordinal"],
        text=row["text"],
        location=json.loads(row["location_json"]),
        embedding=np.frombuffer(row["embedding"], dtype=np.float32),
        embedding_model=row["embedding_model"],
    )


def get_chunk(conn: sqlite3.Connection, chunk_id: str) -> DocChunk | None:
    row = conn.execute("SELECT * FROM doc_chunks WHERE id = ?", (chunk_id,)).fetchone()
    return _from_row(row) if row else None


def chunks_for_file(conn: sqlite3.Connection, file_id: str) -> list[DocChunk]:
    rows = conn.execute(
        "SELECT * FROM doc_chunks WHERE file_id = ? ORDER BY ordinal", (file_id,)
    ).fetchall()
    return [_from_row(row) for row in rows]


def delete_chunks_for_file(conn: sqlite3.Connection, file_id: str) -> None:
    ids = [
        row["id"]
        for row in conn.execute("SELECT id FROM doc_chunks WHERE file_id = ?", (file_id,)).fetchall()
    ]
    for chunk_id in ids:
        conn.execute("DELETE FROM doc_chunks_fts WHERE chunk_id = ?", (chunk_id,))
    conn.execute("DELETE FROM doc_chunks WHERE file_id = ?", (file_id,))
    conn.commit()
