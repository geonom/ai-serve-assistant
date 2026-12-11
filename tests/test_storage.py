import uuid
from io import BytesIO

import pytest

from assistant.storage import FileConflict


def _minimal_pdf_bytes() -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        fig = Figure()
        axis = fig.add_subplot(111)
        axis.text(0.5, 0.5, "Test page")
        pdf.savefig(fig)
    return buffer.getvalue()


def test_new_file_is_stored_under_file_id_not_display_name(storage, project, base_path):
    file = storage.new_file(project.id, path="", name="secret.pdf", content=b"code word lemon")

    hits = list((base_path / "projects" / project.id / "objects").rglob("*"))
    physical_files = [p for p in hits if p.is_file()]
    assert len(physical_files) == 1
    assert file.id in physical_files[0].name
    assert "secret" not in physical_files[0].name


def test_read_content_returns_original_bytes(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"hello world")

    assert storage.read_content(file.id) == b"hello world"


def test_new_file_stores_metadata(storage, project):
    file = storage.new_file(
        project.id, path="Invoices/2026", name="Meier_June.pdf", content=b"%PDF-1.4 ...",
        origin="upload", mime="application/pdf",
    )

    assert file.project_id == project.id
    assert file.path == "Invoices/2026"
    assert file.name == "Meier_June.pdf"
    assert file.mime == "application/pdf"
    assert file.size == len(b"%PDF-1.4 ...")
    assert file.origin == "upload"
    assert file.in_inbox is True


def test_two_projects_may_have_the_same_file_name(storage, conn):
    from assistant import projects as projects_module

    p1 = projects_module.create(conn, name="P1", kind="personal")
    p2 = projects_module.create(conn, name="P2", kind="personal")

    a = storage.new_file(p1.id, path="", name="notes.md", content=b"one")
    b = storage.new_file(p2.id, path="", name="notes.md", content=b"two")

    assert a.id != b.id
    assert storage.read_content(a.id) == b"one"
    assert storage.read_content(b.id) == b"two"


def test_same_name_in_same_folder_raises_conflict_with_suggestion(storage, project):
    storage.new_file(project.id, path="", name="Report.pdf", content=b"one")

    with pytest.raises(FileConflict) as exc_info:
        storage.new_file(project.id, path="", name="Report.pdf", content=b"two")

    assert exc_info.value.suggestion == "Report (2).pdf"


def test_same_name_in_another_folder_is_no_conflict(storage, project):
    storage.new_file(project.id, path="A", name="x.txt", content=b"one")
    b = storage.new_file(project.id, path="B", name="x.txt", content=b"two")

    assert storage.read_content(b.id) == b"two"


def test_rename_changes_name_not_the_path_on_disk(storage, project, base_path):
    file = storage.new_file(project.id, path="", name="old.txt", content=b"content")
    before = storage.get_file(file.id)

    renamed = storage.rename(file.id, new_name="new.txt")

    assert renamed.id == file.id
    assert renamed.name == "new.txt"
    assert storage.read_content(file.id) == b"content"
    # stored on disk under the same file_id -- no move on disk
    hits = list((base_path / "projects" / project.id / "objects").rglob("*"))
    physical_files = [p for p in hits if p.is_file()]
    assert len(physical_files) == 1
    assert before.id in physical_files[0].name


def test_rename_to_the_same_name_is_no_conflict(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    unchanged = storage.rename(file.id, new_name="a.txt")

    assert unchanged.name == "a.txt"


def test_rename_to_an_existing_name_raises_conflict(storage, project):
    storage.new_file(project.id, path="", name="a.txt", content=b"1")
    b = storage.new_file(project.id, path="", name="b.txt", content=b"2")

    with pytest.raises(FileConflict):
        storage.rename(b.id, new_name="a.txt")


def test_move_changes_path(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    moved = storage.move(file.id, new_path="Archive/2026")

    assert moved.id == file.id
    assert moved.path == "Archive/2026"
    assert moved.name == "a.txt"


def test_move_does_not_overwrite_an_existing_file(storage, project):
    storage.new_file(project.id, path="Archive", name="a.txt", content=b"old")
    b = storage.new_file(project.id, path="", name="a.txt", content=b"new")

    with pytest.raises(FileConflict):
        storage.move(b.id, new_path="Archive")

    # untouched
    assert storage.read_content(b.id) == b"new"


def test_file_id_stays_stable_across_rename_and_move(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    after_rename = storage.rename(file.id, new_name="b.txt")
    after_move = storage.move(after_rename.id, new_path="Archive")

    assert file.id == after_rename.id == after_move.id
    assert storage.read_content(file.id) == b"1"


def test_files_for_project_returns_only_its_own_files(storage, conn):
    from assistant import projects as projects_module

    p1 = projects_module.create(conn, name="P1", kind="personal")
    p2 = projects_module.create(conn, name="P2", kind="personal")
    own = storage.new_file(p1.id, path="", name="a.txt", content=b"1")
    storage.new_file(p2.id, path="", name="b.txt", content=b"2")

    found = storage.files_for_project(p1.id)

    assert [f.id for f in found] == [own.id]


def test_files_for_project_without_files_returns_empty_list(storage, project):
    assert storage.files_for_project(project.id) == []


def test_archive_sets_archived_at(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    assert file.archived_at is None

    archived = storage.archive(file.id)

    assert archived.id == file.id
    assert archived.archived_at is not None


def test_files_for_project_leaves_out_archived_by_default(storage, project):
    visible = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    hidden = storage.new_file(project.id, path="", name="b.txt", content=b"2")
    storage.archive(hidden.id)

    found = storage.files_for_project(project.id)

    assert [f.id for f in found] == [visible.id]


def test_files_for_project_include_archived_shows_all(storage, project):
    visible = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    hidden = storage.new_file(project.id, path="", name="b.txt", content=b"2")
    storage.archive(hidden.id)

    found = storage.files_for_project(project.id, include_archived=True)

    assert {f.id for f in found} == {visible.id, hidden.id}


def test_restore_clears_archived_at(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    storage.archive(file.id)

    restored = storage.restore(file.id)

    assert restored.archived_at is None


def test_delete_permanently_without_archiving_raises(storage, project):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    with pytest.raises(ValueError):
        storage.delete_permanently(file.id)


def test_delete_permanently_removes_row_versions_and_blobs(storage, project, base_path):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1", origin="generated")
    storage.update(file.id, content=b"2")  # create a second version on disk
    storage.archive(file.id)

    object_folder = base_path / "projects" / project.id / "objects" / file.id[:2]
    assert any(object_folder.iterdir())

    storage.delete_permanently(file.id)

    with pytest.raises(KeyError):
        storage.get_file(file.id)
    assert storage.list_versions(file.id) == []
    remaining = [p for p in object_folder.iterdir() if file.id in p.name] if object_folder.exists() else []
    assert remaining == []


def test_delete_permanently_removes_its_artifact_rows(storage, project, conn):
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    storage.archive(file.id)
    conn.execute(
        "INSERT INTO threads (id, project_id, title, created_at) VALUES (?, ?, 'T', '2026-01-01')",
        (uuid.uuid4().hex, project.id),
    )
    job_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO jobs (id, thread_id, project_id, status, goal_json, created_at) "
        "SELECT ?, id, ?, 'done', '\"Goal\"', '2026-01-01' FROM threads LIMIT 1",
        (job_id, project.id),
    )
    conn.execute(
        "INSERT INTO artifacts (id, job_id, file_id, kind, title) VALUES (?, ?, ?, 'file', 'A')",
        (uuid.uuid4().hex, job_id, file.id),
    )
    conn.commit()

    storage.delete_permanently(file.id)

    leftovers = conn.execute("SELECT * FROM artifacts WHERE file_id = ?", (file.id,)).fetchall()
    assert leftovers == []


def test_new_file_creates_first_version(storage, project, conn):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"month,value\n")

    assert file.current_version == 1
    row = conn.execute(
        "SELECT version, size, sha256 FROM file_versions WHERE file_id = ?", (file.id,)
    ).fetchone()
    assert row["version"] == 1
    assert row["size"] == file.size
    assert row["sha256"] == file.sha256


def test_update_replaces_content_and_raises_version(storage, project):
    file = storage.new_file(
        project.id, path="", name="report.csv", content=b"old", origin="generated"
    )

    updated = storage.update(file.id, content=b"new")

    assert updated.id == file.id
    assert updated.current_version == 2
    assert storage.read_content(file.id) == b"new"


def test_update_counts_versions_up_on_every_call(storage, project, conn):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"v1", origin="generated")
    storage.update(file.id, content=b"v2")
    third = storage.update(file.id, content=b"v3")

    assert third.current_version == 3
    assert storage.read_content(file.id) == b"v3"
    versions = conn.execute(
        "SELECT version FROM file_versions WHERE file_id = ? ORDER BY version", (file.id,)
    ).fetchall()
    assert [v["version"] for v in versions] == [1, 2, 3]


def test_update_keeps_the_old_version_on_disk(storage, project, base_path):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")

    hits = list((base_path / "projects" / project.id / "objects").rglob("*"))
    contents = {p.read_bytes() for p in hits if p.is_file()}
    assert contents == {b"version one", b"version two"}


def test_update_refuses_an_uploaded_file(storage, project):
    file = storage.new_file(
        project.id, path="", name="original.csv", content=b"user data", origin="upload"
    )

    with pytest.raises(ValueError, match="generated"):
        storage.update(file.id, content=b"changed")

    assert storage.read_content(file.id) == b"user data"


def test_read_version_reads_an_old_version_correctly(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")

    assert storage.read_version(file.id, 1) == b"version one"
    assert storage.read_version(file.id, 2) == b"version two"


def test_read_version_raises_for_a_missing_version(storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")

    with pytest.raises(KeyError):
        storage.read_version(file.id, 99)


def test_text_diff_returns_lines_for_text(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"year,value\n2024,1\n", origin="generated"
    )
    storage.update(file.id, content=b"year,value\n2024,1\n2025,2\n")

    lines = storage.text_diff(file.id, 1, 2)

    text = "\n".join(lines)
    assert "+2025,2" in text
    assert "year,value" in text  # an unchanged line stays visible as context


def test_text_diff_returns_none_for_binary_content(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.png", content=b"\x89PNG\r\n\x1a\n\x00\x01", origin="generated"
    )
    storage.update(file.id, content=b"\x89PNG\r\n\x1a\n\x00\x02")

    assert storage.text_diff(file.id, 1, 2) is None


def test_text_diff_returns_none_for_a_missing_version(storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")

    assert storage.text_diff(file.id, 1, 99) is None


def test_roll_back_creates_a_new_version_with_the_old_content(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")

    rolled_back = storage.roll_back(file.id)

    assert rolled_back.id == file.id
    assert rolled_back.current_version == 3
    assert storage.read_content(file.id) == b"version one"
    # the broken v2 stays on disk -- nothing overwritten, in line with
    # update()'s never-overwrite promise.
    assert storage.read_version(file.id, 2) == b"version two"


def test_roll_back_raises_when_only_one_version_exists(storage, project):
    file = storage.new_file(project.id, path="", name="a.csv", content=b"one", origin="generated")

    with pytest.raises(ValueError):
        storage.roll_back(file.id)


def test_roll_back_with_target_version_jumps_back_to_it(storage, project):
    # More than one step back -- jump to any earlier version, not only the
    # one right before.
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")
    storage.update(file.id, content=b"version three")

    rolled_back = storage.roll_back(file.id, target_version=1)

    assert rolled_back.current_version == 4
    assert storage.read_content(file.id) == b"version one"


def test_roll_back_without_target_version_goes_one_step_back(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")

    rolled_back = storage.roll_back(file.id)

    assert rolled_back.current_version == 3
    assert storage.read_content(file.id) == b"version one"


def test_roll_back_with_invalid_target_version_raises(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"version one", origin="generated"
    )
    storage.update(file.id, content=b"version two")

    with pytest.raises(ValueError):
        storage.roll_back(file.id, target_version=0)
    with pytest.raises(ValueError):
        storage.roll_back(file.id, target_version=2)  # the current version itself
    with pytest.raises(ValueError):
        storage.roll_back(file.id, target_version=99)


def test_list_versions_returns_all_versions_sorted(storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"one", origin="generated"
    )
    storage.update(file.id, content=b"two")
    storage.update(file.id, content=b"three")

    versions = storage.list_versions(file.id)

    assert [v.version for v in versions] == [1, 2, 3]
    assert versions[-1].size == len(b"three")
    assert versions[0].sha256 is not None
    assert versions[0].created_at is not None


def test_update_keeps_the_same_file_id_and_name(storage, project):
    file = storage.new_file(
        project.id, path="", name="report.csv", content=b"old", origin="generated"
    )

    updated = storage.update(file.id, content=b"new")

    assert updated.id == file.id
    assert updated.name == "report.csv"
    # no second files row -- still only one file of this name in the project
    found = storage.files_for_project(project.id)
    assert [f.id for f in found] == [file.id]


def test_thumbnail_renders_the_first_page_as_png(storage, project):
    file = storage.new_file(project.id, path="", name="report.pdf", content=_minimal_pdf_bytes(), mime="application/pdf")

    png = storage.thumbnail(file.id)

    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_thumbnail_is_cached_on_disk(storage, project, base_path):
    file = storage.new_file(project.id, path="", name="report.pdf", content=_minimal_pdf_bytes(), mime="application/pdf")

    first = storage.thumbnail(file.id)
    cache_hits = list((base_path / "projects" / project.id / "objects").rglob("*.thumb.png"))

    assert len(cache_hits) == 1
    second = storage.thumbnail(file.id)
    assert second == first


def test_thumbnail_refuses_non_pdf(storage, project):
    file = storage.new_file(project.id, path="", name="notes.txt", content=b"hello", mime="text/plain")

    with pytest.raises(ValueError):
        storage.thumbnail(file.id)


def test_thumbnail_of_unknown_file_raises(storage):
    with pytest.raises(KeyError):
        storage.thumbnail("does-not-exist")
