from assistant import deletion_log as deletion_log_module


def test_record_and_list_all(conn, project):
    deletion_log_module.record(
        conn, kind="file", entity_id="d1", project_id=project.id,
        deleted_by_display="Alice", reason="Test reason",
    )

    entries = deletion_log_module.list_all(conn)

    assert len(entries) == 1
    e = entries[0]
    assert e.kind == "file"
    assert e.entity_id == "d1"
    assert e.project_id == project.id
    assert e.deleted_by_display == "Alice"
    assert e.reason == "Test reason"
    assert e.deleted_at


def test_record_without_reason(conn, project):
    deletion_log_module.record(
        conn, kind="thread", entity_id="t1", project_id=project.id,
        deleted_by_display="Admin",
    )

    entry = deletion_log_module.list_all(conn)[0]
    assert entry.reason is None


def test_record_unknown_kind(conn, project):
    import pytest

    with pytest.raises(ValueError):
        deletion_log_module.record(
            conn, kind="unknown", entity_id="x", project_id=project.id,
            deleted_by_display="Admin",
        )


def test_list_all_newest_first(conn, project):
    deletion_log_module.record(
        conn, kind="message", entity_id="m1", project_id=project.id, deleted_by_display="Alice",
    )
    deletion_log_module.record(
        conn, kind="message", entity_id="m2", project_id=project.id, deleted_by_display="Bob",
    )

    entries = deletion_log_module.list_all(conn)

    assert [e.entity_id for e in entries] == ["m2", "m1"]


def test_list_all_without_project_id(conn):
    # the project itself may be the deleted thing -- project_id may be None
    deletion_log_module.record(
        conn, kind="project", entity_id="p1", project_id=None, deleted_by_display="Admin",
    )

    entry = deletion_log_module.list_all(conn)[0]
    assert entry.project_id is None
