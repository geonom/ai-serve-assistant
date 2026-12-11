"""Activity feed across projects for the start page ("activity history ... orientation among colleagues, not
surveillance"). `text` is stored ready-worded (not type + parameters rendered only when read) -- no template system
per event type needed."""
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from assistant.users import User


@dataclass(frozen=True)
class Activity:
    id: str
    project_id: str
    user_id: str | None
    display_name: str
    kind: str
    text: str
    target_type: str | None
    target_id: str | None
    created_at: str


def record(
    conn: sqlite3.Connection,
    project_id: str,
    user: User,
    kind: str,
    text: str,
    target_type: str | None = None,
    target_id: str | None = None,
) -> None:
    # Bypass users (admin, "none" mode) have no real users row -- user_id stays NULL, the display name is still
    # stored as a snapshot.
    user_id = None if user.is_admin else user.id
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO activities "
        "(id, project_id, user_id, display_name, kind, text, target_type, target_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            uuid.uuid4().hex, project_id, user_id, user.display_name, kind, text,
            target_type, target_id, created_at,
        ),
    )
    conn.commit()


def for_projects(
    conn: sqlite3.Connection, project_ids: list[str], limit: int = 30
) -> list[Activity]:
    if not project_ids:
        return []
    placeholders = ",".join("?" * len(project_ids))
    rows = conn.execute(
        f"SELECT id, project_id, user_id, display_name, kind, text, target_type, target_id, created_at "
        f"FROM activities WHERE project_id IN ({placeholders}) "
        f"ORDER BY created_at DESC LIMIT ?",
        (*project_ids, limit),
    ).fetchall()
    return [Activity(**dict(row)) for row in rows]
