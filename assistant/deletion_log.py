"""Minimal record of deletions (GDPR Art. 5(2), accountability) -- not a full audit log, only one unchangeable row
per permanent deletion: what, when, by whom. Nothing of the deleted thing's content itself."""
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

KINDS = {"project", "thread", "message", "file"}


@dataclass(frozen=True)
class Deletion:
    id: str
    kind: str
    entity_id: str
    project_id: str | None
    deleted_by_display: str
    deleted_at: str
    reason: str | None


def record(
    conn: sqlite3.Connection,
    kind: str,
    entity_id: str,
    project_id: str | None,
    deleted_by_display: str,
    reason: str | None = None,
) -> None:
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind!r}")
    deleted_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO deletions (id, kind, entity_id, project_id, deleted_by_display, "
        "deleted_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (uuid.uuid4().hex, kind, entity_id, project_id, deleted_by_display, deleted_at, reason),
    )
    conn.commit()


def list_all(conn: sqlite3.Connection) -> list[Deletion]:
    rows = conn.execute(
        "SELECT id, kind, entity_id, project_id, deleted_by_display, deleted_at, reason "
        "FROM deletions ORDER BY deleted_at DESC"
    ).fetchall()
    return [Deletion(**dict(row)) for row in rows]
