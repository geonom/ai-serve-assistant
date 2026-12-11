import asyncio
import io


async def _wait_until_indexed(conn, file_id, timeout=5.0):
    rounds = int(timeout / 0.01)
    for _ in range(rounds):
        row = conn.execute("SELECT indexed_at FROM files WHERE id = ?", (file_id,)).fetchone()
        if row["indexed_at"] is not None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"file {file_id} was not indexed in time")


async def test_file_upload_stores_and_redirects(client, storage, project):
    r = await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("notes.txt", b"Hello world", "text/plain")},
    )

    assert r.status_code == 200  # httpx follows the redirect
    [file] = storage.files_for_project(project.id)
    assert file.name == "notes.txt"
    assert storage.read_content(file.id) == b"Hello world"


async def test_file_upload_with_hx_request_returns_context_list_fragment(client, storage, project):
    r = await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("notes.txt", b"Hello world", "text/plain")},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "notes.txt" in r.text
    assert "<html" not in r.text
    assert 'data-context-list="files"' in r.text


async def test_file_trash_with_hx_request_returns_context_list_fragment(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    r = await client.post(
        f"/projects/{project.id}/files/{file.id}/trash", headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert "a.txt" not in r.text  # archived, no longer appears in the active list


async def test_project_page_shows_preview_trigger(client, storage, project):
    await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("report.pdf", b"...", "application/pdf")},
    )

    r = await client.get(f"/projects/{project.id}")

    assert 'file-name' in r.text
    assert 'data-file-mime="application/pdf"' in r.text
    assert '/static/file_preview.js' in r.text
    assert '/static/tabs.js' in r.text


async def test_file_upload_unknown_project_gives_404(client):
    r = await client.post(
        "/projects/does-not-exist/files",
        files={"file": ("a.txt", b"x", "text/plain")},
    )
    assert r.status_code == 404


async def test_file_upload_conflict_gives_409(client, project):
    data = {"file": ("a.txt", b"x", "text/plain")}
    await client.post(f"/projects/{project.id}/files", files=data)

    r = await client.post(f"/projects/{project.id}/files", files=data)

    assert r.status_code == 409


async def test_file_upload_indexes_supported_type_automatically(client, conn, storage, project):
    await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("notes.txt", "A runestone is a memorial stone.".encode(), "text/plain")},
    )
    [file] = storage.files_for_project(project.id)

    await _wait_until_indexed(conn, file.id)

    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_file_upload_indexes_audio_automatically_by_transcription(
    client, conn, storage, project, fake_media
):
    fake_media.stt_answer = "A runestone is an inscribed memorial stone."

    await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("recording.ogg", b"fake-audio-bytes", "application/ogg")},
    )
    [file] = storage.files_for_project(project.id)

    await _wait_until_indexed(conn, file.id)

    hits = conn.execute(
        "SELECT chunk_id FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'runestone'"
    ).fetchall()
    assert len(hits) == 1


async def test_file_upload_does_not_index_unsupported_type(client, conn, storage, project):
    r = await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("image.png", b"\x89PNG\r\n\x1a\n...", "image/png")},
    )

    assert r.status_code == 200
    [file] = storage.files_for_project(project.id)
    await asyncio.sleep(0.05)  # no background task expected, give it a moment
    row = conn.execute("SELECT indexed_at FROM files WHERE id = ?", (file.id,)).fetchone()
    assert row["indexed_at"] is None


async def test_project_page_shows_uploaded_files(client, storage, project):
    await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("report.pdf", b"...", "application/pdf")},
    )

    r = await client.get(f"/projects/{project.id}")

    assert "report.pdf" in r.text


def _minimal_pdf_bytes() -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig = Figure()
        axes = fig.add_subplot(111)
        axes.text(0.5, 0.5, "Test page")
        pdf.savefig(fig)
    return buffer.getvalue()


async def test_thumbnail_returns_png_for_pdf(client, storage, project):
    file = storage.new_file(
        project.id, path="", name="report.pdf", content=_minimal_pdf_bytes(), mime="application/pdf",
    )

    r = await client.get(f"/files/{file.id}/thumbnail")

    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


async def test_thumbnail_non_pdf_gives_404(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"hello", mime="text/plain")

    r = await client.get(f"/files/{file.id}/thumbnail")

    assert r.status_code == 404


async def test_thumbnail_unknown_file_gives_404(client):
    r = await client.get("/files/does-not-exist/thumbnail")
    assert r.status_code == 404


async def test_transcript_save_updates_text(client, storage, project, fake_media):
    file = storage.new_file(
        project.id, path="", name="recording.ogg", content=b"fake-bytes", origin="upload", mime="application/ogg",
    )

    r = await client.post(f"/files/{file.id}/transcript", data={"text": "Corrected text."})

    assert r.status_code == 200
    assert storage.get_file(file.id).transcript == "Corrected text."


async def test_transcript_save_non_audio_gives_404(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"hello", mime="text/plain")

    r = await client.post(f"/files/{file.id}/transcript", data={"text": "Whatever."})

    assert r.status_code == 404


async def test_transcript_save_unknown_file_gives_404(client):
    r = await client.post("/files/does-not-exist/transcript", data={"text": "Whatever."})
    assert r.status_code == 404


async def test_file_content_version_returns_bytes_of_given_version(client, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"v1", origin="generated", mime="text/csv"
    )
    storage.update(file.id, content=b"v2")

    r_old = await client.get(f"/files/{file.id}/content/1")
    r_new = await client.get(f"/files/{file.id}/content/2")

    assert r_old.status_code == 200
    assert r_old.content == b"v1"
    assert r_old.headers["content-type"] == "text/csv; charset=utf-8"
    assert r_new.content == b"v2"


async def test_file_content_version_unknown_file_gives_404(client):
    r = await client.get("/files/does-not-exist/content/1")
    assert r.status_code == 404


async def test_file_content_version_unknown_version_gives_404(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"v1", origin="generated")

    r = await client.get(f"/files/{file.id}/content/99")

    assert r.status_code == 404


async def test_versions_page_shows_all_versions_and_marks_current(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")
    storage.update(file.id, content=b"two")
    storage.update(file.id, content=b"three")

    r = await client.get(f"/files/{file.id}/versions")

    assert r.status_code == 200
    assert "a.csv" in r.text
    assert "v1" in r.text
    assert "v2" in r.text
    assert "v3" in r.text
    assert f"/files/{file.id}/content/1" in r.text
    assert f"/files/{file.id}/versions/1/restore" in r.text
    # the current version has no restore button
    assert f"/files/{file.id}/versions/3/restore" not in r.text


async def test_versions_page_unknown_file_gives_404(client):
    r = await client.get("/files/does-not-exist/versions")
    assert r.status_code == 404


async def test_versions_restore_restores_the_given_version(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")
    storage.update(file.id, content=b"two")
    storage.update(file.id, content=b"three")

    r = await client.post(f"/files/{file.id}/versions/1/restore")

    assert r.status_code == 200
    updated = storage.get_file(file.id)
    assert updated.current_version == 4
    assert storage.read_content(file.id) == b"one"


async def test_versions_restore_unknown_file_gives_404(client):
    r = await client.post("/files/does-not-exist/versions/1/restore")
    assert r.status_code == 404


async def test_versions_restore_invalid_version_gives_409(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")

    r = await client.post(f"/files/{file.id}/versions/1/restore")

    assert r.status_code == 409


async def test_project_page_shows_version_badge_with_several_versions(client, storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")
    storage.update(file.id, content=b"two")

    r = await client.get(f"/projects/{project.id}")

    assert f"/files/{file.id}/versions" in r.text
    assert "v2" in r.text
