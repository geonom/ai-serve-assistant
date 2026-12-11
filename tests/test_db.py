import sqlite3

from assistant import db as db_module


def test_connect_creates_database_file(base_path):
    conn = db_module.connect(base_path / "assistant.db")
    conn.close()

    assert (base_path / "assistant.db").exists()


def test_connect_enables_wal_mode(conn):
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_connect_enables_foreign_keys(conn):
    on = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert on == 1


def test_schema_creates_projects_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(projects)")}
    assert columns == {"id", "name", "kind", "created_at", "archived_at", "description", "color"}


def test_schema_creates_files_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(files)")}
    assert columns == {
        "id", "project_id", "path", "name", "mime", "size",
        "sha256", "origin", "created_at", "indexed_at", "in_inbox", "archived_at",
        "current_version", "transcript",
    }


def test_schema_creates_file_versions_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(file_versions)")}
    assert columns == {"id", "file_id", "version", "size", "sha256", "created_at"}


def test_schema_creates_threads_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(threads)")}
    assert columns == {"id", "project_id", "title", "created_at", "system_prompt", "deleted_at"}


def test_schema_creates_messages_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    assert columns == {"id", "thread_id", "role", "content", "created_at", "deleted_at"}


def test_schema_creates_jobs_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
    assert columns == {
        "id", "thread_id", "project_id", "status", "goal_json",
        "created_at", "started_at", "confirmed_at", "finished_at", "error",
        "required_tools_json", "required_counts_json",
    }


def test_schema_creates_job_steps_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(job_steps)")}
    assert columns == {
        "id", "job_id", "ordinal", "tool", "arguments_json", "status",
        "reason", "result_json", "started_at", "finished_at", "error", "category",
    }


def test_schema_job_steps_status_allows_proposed(conn, project):
    conn.execute(
        "INSERT INTO threads (id, project_id, title, created_at) "
        "VALUES ('t1', ?, 'Thread', '2026-01-01')",
        (project.id,),
    )
    conn.execute(
        "INSERT INTO jobs (id, thread_id, project_id, status, goal_json, created_at) "
        "VALUES ('j1', 't1', ?, 'running', '\"Goal\"', '2026-01-01')",
        (project.id,),
    )

    conn.execute(
        "INSERT INTO job_steps (id, job_id, ordinal, tool, arguments_json, status) "
        "VALUES ('s1', 'j1', 0, 'x', '{}', 'proposed')"
    )

    status = conn.execute("SELECT status FROM job_steps").fetchone()[0]
    assert status == "proposed"


def test_schema_creates_artifacts_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(artifacts)")}
    assert columns == {"id", "job_id", "file_id", "kind", "title"}


def test_schema_creates_doc_chunks_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(doc_chunks)")}
    assert columns == {
        "id", "file_id", "ordinal", "text", "location_json", "embedding", "embedding_model",
    }


def test_schema_creates_doc_chunks_fts(conn):
    # FTS5 virtual tables don't show up in PRAGMA table_info, but a full-text
    # search must work without raising.
    hits = conn.execute("SELECT rowid FROM doc_chunks_fts WHERE doc_chunks_fts MATCH 'test'").fetchall()
    assert hits == []


def test_schema_creates_settings_table_with_one_row(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(settings)")}
    assert columns == {"id", "max_steps", "plan_threshold", "repeat_threshold", "system_prompt"}
    row = conn.execute(
        "SELECT max_steps, plan_threshold, repeat_threshold, system_prompt FROM settings"
    ).fetchone()
    assert dict(row) == {
        "max_steps": 20, "plan_threshold": 5, "repeat_threshold": 3, "system_prompt": "",
    }
    count = conn.execute("SELECT count(*) FROM settings").fetchone()[0]
    assert count == 1


def test_schema_creates_deletions_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(deletions)")}
    assert columns == {
        "id", "kind", "entity_id", "project_id", "deleted_by_display", "deleted_at", "reason",
    }


def test_schema_creates_users_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
    assert columns == {
        "id", "tailscale_login", "display_name", "created_at", "deactivated_at",
        "onboarding_seen_at", "sub",   # sub: unified identity
    }


def test_schema_creates_activities_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(activities)")}
    assert columns == {
        "id", "project_id", "user_id", "display_name", "kind", "text", "target_type",
        "target_id", "created_at",
    }


def test_schema_creates_dashboard_settings_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(dashboard_settings)")}
    assert columns == {"user_id", "module", "visible", "position"}


def test_schema_creates_tasks_table(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    assert columns == {
        "id", "project_id", "title", "done_at", "due_at",
        "created_by_display_name", "created_at",
    }


def test_connect_is_idempotent(base_path):
    # connecting twice to the same file must not fail on the existing schema
    first = db_module.connect(base_path / "assistant.db")
    first.close()
    second = db_module.connect(base_path / "assistant.db")
    second.close()


def test_add_missing_columns_is_a_no_op_on_a_fresh_database(conn):
    columns_before = {row[1] for row in conn.execute("PRAGMA table_info(projects)")}
    assert "color" in columns_before

    db_module._add_missing_columns(conn)  # must not fail, the column is already there

    columns_after = {row[1] for row in conn.execute("PRAGMA table_info(projects)")}
    assert columns_after == columns_before


def test_add_missing_columns_adds_a_missing_column(base_path):
    # Build an old database by hand -- projects WITHOUT color, with existing
    # data that must survive the ALTER TABLE.
    path = base_path / "old.db"
    raw = sqlite3.connect(path)
    raw.execute(
        "CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, "
        "created_at TEXT NOT NULL, archived_at TEXT, description TEXT)"
    )
    raw.execute(
        "INSERT INTO projects (id, name, kind, created_at) VALUES ('p1', 'Old project', 'personal', 'x')"
    )
    raw.commit()
    raw.close()

    conn = db_module.connect(path)

    columns = {row[1] for row in conn.execute("PRAGMA table_info(projects)")}
    assert "color" in columns
    row = conn.execute("SELECT name, color FROM projects WHERE id = 'p1'").fetchone()
    assert dict(row) == {"name": "Old project", "color": None}
    conn.close()
