"""Thread and message repository."""
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from assistant import jobs as jobs_module
from assistant import settings as settings_module

ROLES = {"user", "assistant"}


@dataclass(frozen=True)
class Thread:
    id: str
    project_id: str
    title: str
    created_at: str
    system_prompt: str | None = None
    deleted_at: str | None = None


@dataclass(frozen=True)
class Message:
    id: str
    thread_id: str
    role: str
    content: str
    created_at: str
    deleted_at: str | None = None


def create(conn: sqlite3.Connection, project_id: str, title: str) -> Thread:
    thread_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO threads (id, project_id, title, created_at) VALUES (?, ?, ?, ?)",
        (thread_id, project_id, title, created_at),
    )
    conn.commit()
    return Thread(id=thread_id, project_id=project_id, title=title, created_at=created_at)


def get(conn: sqlite3.Connection, thread_id: str) -> Thread | None:
    row = conn.execute(
        "SELECT id, project_id, title, created_at, system_prompt, deleted_at "
        "FROM threads WHERE id = ?",
        (thread_id,),
    ).fetchone()
    return Thread(**dict(row)) if row else None


def list_for_project(
    conn: sqlite3.Connection, project_id: str, include_deleted: bool = False
) -> list[Thread]:
    clause = "" if include_deleted else "AND deleted_at IS NULL "
    rows = conn.execute(
        f"SELECT id, project_id, title, created_at, system_prompt, deleted_at FROM threads "
        f"WHERE project_id = ? {clause}ORDER BY created_at",
        (project_id,),
    ).fetchall()
    return [Thread(**dict(row)) for row in rows]


def rename(conn: sqlite3.Connection, thread_id: str, title: str) -> Thread:
    conn.execute("UPDATE threads SET title = ? WHERE id = ?", (title, thread_id))
    conn.commit()
    return get(conn, thread_id)


def set_system_prompt(conn: sqlite3.Connection, thread_id: str, system_prompt: str | None) -> Thread:
    conn.execute(
        "UPDATE threads SET system_prompt = ? WHERE id = ?",
        (system_prompt, thread_id),
    )
    conn.commit()
    return get(conn, thread_id)


def effective_system_prompt(conn: sqlite3.Connection, thread: Thread) -> str | None:
    if thread.system_prompt:
        return thread.system_prompt
    general = settings_module.get(conn).system_prompt
    return general or None


def add_message(
    conn: sqlite3.Connection, thread_id: str, role: str, content: str
) -> Message:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role!r}")
    message_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO messages (id, thread_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
        (message_id, thread_id, role, content, created_at),
    )
    conn.commit()
    return Message(id=message_id, thread_id=thread_id, role=role, content=content, created_at=created_at)


def list_messages(
    conn: sqlite3.Connection, thread_id: str, include_deleted: bool = False
) -> list[Message]:
    clause = "" if include_deleted else "AND deleted_at IS NULL "
    rows = conn.execute(
        f"SELECT id, thread_id, role, content, created_at, deleted_at FROM messages "
        f"WHERE thread_id = ? {clause}ORDER BY created_at",
        (thread_id,),
    ).fetchall()
    return [Message(**dict(row)) for row in rows]


def _get_message(conn: sqlite3.Connection, message_id: str) -> Message:
    row = conn.execute(
        "SELECT id, thread_id, role, content, created_at, deleted_at FROM messages WHERE id = ?",
        (message_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"No message with id={message_id!r}")
    return Message(**dict(row))


def trash_message(conn: sqlite3.Connection, message_id: str) -> Message:
    deleted_at = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE messages SET deleted_at = ? WHERE id = ?", (deleted_at, message_id))
    conn.commit()
    return _get_message(conn, message_id)


def restore_message(conn: sqlite3.Connection, message_id: str) -> Message:
    conn.execute("UPDATE messages SET deleted_at = NULL WHERE id = ?", (message_id,))
    conn.commit()
    return _get_message(conn, message_id)


def delete_message_permanently(conn: sqlite3.Connection, message_id: str) -> None:
    message = _get_message(conn, message_id)
    if message.deleted_at is None:
        raise ValueError(
            f"Message {message_id!r} must be in the trash before it can be deleted permanently"
        )
    conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
    conn.commit()


def trash(conn: sqlite3.Connection, thread_id: str) -> Thread:
    deleted_at = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE threads SET deleted_at = ? WHERE id = ?", (deleted_at, thread_id))
    conn.commit()
    return get(conn, thread_id)


def restore(conn: sqlite3.Connection, thread_id: str) -> Thread:
    conn.execute("UPDATE threads SET deleted_at = NULL WHERE id = ?", (thread_id,))
    conn.commit()
    return get(conn, thread_id)


def delete_permanently(conn: sqlite3.Connection, thread_id: str) -> None:
    # Trash and GDPR Art. 17: a deliberate exception to "never delete", so
    # only possible from the trash. Deletes this thread's jobs/steps/artifact
    # rows -- NOT the files they refer to, which live on in the project.
    thread = get(conn, thread_id)
    if thread is None:
        raise KeyError(f"No thread with id={thread_id!r}")
    if thread.deleted_at is None:
        raise ValueError(
            f"Thread {thread_id!r} must be in the trash before it can be deleted permanently"
        )
    for job in jobs_module.jobs_for_thread(conn, thread_id):
        conn.execute("DELETE FROM artifacts WHERE job_id = ?", (job.id,))
        conn.execute("DELETE FROM job_steps WHERE job_id = ?", (job.id,))
        conn.execute("DELETE FROM jobs WHERE id = ?", (job.id,))
    conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
    conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
    conn.commit()
