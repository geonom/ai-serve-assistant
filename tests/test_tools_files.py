from assistant.tools import registry


def test_archive_archives_all_given_files(ctx, storage, project):
    a = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    b = storage.new_file(project.id, path="", name="b.txt", content=b"2")

    result = registry.get("files.archive").function(ctx, file_ids=[a.id, b.id])

    assert "2" in result.summary
    assert storage.get_file(a.id).archived_at is not None
    assert storage.get_file(b.id).archived_at is not None


def test_archive_is_registered_as_writing():
    d = registry.get("files.archive")
    assert d.role == "editor"
    assert d.writes is True


def test_move_changes_path(ctx, storage, project):
    stored = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    result = registry.get("files.move").function(
        ctx, file_id=stored.id, new_path="Archive/2026"
    )

    assert storage.get_file(stored.id).path == "Archive/2026"
    assert "a.txt" in result.summary


def test_move_is_registered_as_writing():
    d = registry.get("files.move")
    assert d.role == "editor"
    assert d.writes is True


def test_list_returns_id_name_and_mime_per_file(ctx, storage, project):
    # Without this list the model can never map a file named by its name to
    # a real file_id -- next_step() otherwise never gets to see a project
    # file list (found live: upload and chat are completely separate routes).
    a = storage.new_file(project.id, path="", name="Report.pdf", content=b"1", mime="application/pdf")
    b = storage.new_file(project.id, path="", name="Note.mp3", content=b"2", mime="audio/mpeg")

    result = registry.get("files.list").function(ctx)

    entries = {e["file_id"]: e for e in result.data["files"]}
    assert entries[a.id] == {"file_id": a.id, "name": "Report.pdf", "mime": "application/pdf"}
    assert entries[b.id] == {"file_id": b.id, "name": "Note.mp3", "mime": "audio/mpeg"}
    assert "2" in result.summary


def test_list_without_files_returns_empty_list(ctx, storage, project):
    result = registry.get("files.list").function(ctx)

    assert result.data["files"] == []


def test_list_ignores_archived_files(ctx, storage, project):
    active = storage.new_file(project.id, path="", name="active.txt", content=b"1")
    archived = storage.new_file(project.id, path="", name="old.txt", content=b"2")
    storage.archive(archived.id)

    result = registry.get("files.list").function(ctx)

    ids = {e["file_id"] for e in result.data["files"]}
    assert ids == {active.id}


def test_list_shows_sheet_names_for_xlsx(ctx, storage, project):
    # The model must know the real sheet names before it can call
    # table.compute with sheet=... -- otherwise it guesses (see the general
    # files.list reason above). Deliberately given in the call that habitually
    # comes first anyway instead of a tool of its own.
    import io

    import openpyxl

    workbook = openpyxl.Workbook()
    workbook.active.title = "First"
    workbook.create_sheet("Second")
    buffer = io.BytesIO()
    workbook.save(buffer)
    stored = storage.new_file(
        project.id, path="", name="multisheet.xlsx", content=buffer.getvalue(),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    result = registry.get("files.list").function(ctx)

    entry = next(e for e in result.data["files"] if e["file_id"] == stored.id)
    assert entry["sheets"] == ["First", "Second"]


def test_list_is_registered_as_reading():
    d = registry.get("files.list")
    assert d.role == "reader"
    assert d.writes is False
