"""Task repository (start page). Per project, the personal one too -- no two-step trash as for files, messages and
threads: short-lived checklists are not content that data-protection rules care about."""
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Task:
    id: str
    project_id: str
    title: str
    done_at: str | None
    due_at: str | None
    created_by_display_name: str
    created_at: str


def create(
    conn: sqlite3.Connection,
    project_id: str,
    title: str,
    created_by_display_name: str,
    due_at: str | None = None,
) -> Task:
    task_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO tasks "
        "(id, project_id, title, due_at, created_by_display_name, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (task_id, project_id, title, due_at, created_by_display_name, created_at),
    )
    conn.commit()
    return get(conn, task_id)


def get(conn: sqlite3.Connection, task_id: str) -> Task | None:
    row = conn.execute(
        "SELECT id, project_id, title, done_at, due_at, created_by_display_name, "
        "created_at FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    return Task(**dict(row)) if row else None


def for_project(
    conn: sqlite3.Connection, project_id: str, include_done: bool = True
) -> list[Task]:
    clause = "" if include_done else "AND done_at IS NULL "
    rows = conn.execute(
        f"SELECT id, project_id, title, done_at, due_at, created_by_display_name, "
        f"created_at FROM tasks "
        f"WHERE project_id = ? {clause}ORDER BY created_at",
        (project_id,),
    ).fetchall()
    return [Task(**dict(row)) for row in rows]


def mark_done(conn: sqlite3.Connection, task_id: str) -> Task:
    done_at = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE tasks SET done_at = ? WHERE id = ?", (done_at, task_id))
    conn.commit()
    return get(conn, task_id)


def mark_open(conn: sqlite3.Connection, task_id: str) -> Task:
    conn.execute("UPDATE tasks SET done_at = NULL WHERE id = ?", (task_id,))
    conn.commit()
    return get(conn, task_id)


def delete(conn: sqlite3.Connection, task_id: str) -> None:
    conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    conn.commit()


def open_for_projects(conn: sqlite3.Connection, project_ids: list[str]) -> list[Task]:
    # For the dashboard: open tasks across all of a person's projects, same pattern as activity.for_projects.
    if not project_ids:
        return []
    placeholders = ",".join("?" * len(project_ids))
    rows = conn.execute(
        f"SELECT id, project_id, title, done_at, due_at, created_by_display_name, "
        f"created_at FROM tasks "
        f"WHERE project_id IN ({placeholders}) AND done_at IS NULL "
        f"ORDER BY created_at",
        project_ids,
    ).fetchall()
    return [Task(**dict(row)) for row in rows]
