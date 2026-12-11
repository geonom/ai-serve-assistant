"""Project repository."""
import colorsys
import sqlite3
import uuid
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone

from assistant import threads as threads_module
from assistant.knowledge import index as index_module
from assistant.storage import Storage

KINDS = {"personal", "shared"}


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    kind: str
    created_at: str
    archived_at: str | None
    description: str | None = None
    color: str | None = None


def create(conn: sqlite3.Connection, name: str, kind: str) -> Project:
    if kind not in KINDS:
        raise ValueError(f"Unknown project kind: {kind!r}")
    project_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO projects (id, name, kind, created_at) VALUES (?, ?, ?, ?)",
        (project_id, name, kind, created_at),
    )
    conn.commit()
    return Project(id=project_id, name=name, kind=kind, created_at=created_at, archived_at=None)


def get(conn: sqlite3.Connection, project_id: str) -> Project | None:
    row = conn.execute(
        "SELECT id, name, kind, created_at, archived_at, description, color FROM projects WHERE id = ?",
        (project_id,),
    ).fetchone()
    if row is None:
        return None
    return Project(**dict(row))


def all(conn: sqlite3.Connection, include_archived: bool = False) -> list[Project]:
    clause = "" if include_archived else "WHERE archived_at IS NULL "
    rows = conn.execute(
        f"SELECT id, name, kind, created_at, archived_at, description, color FROM projects "
        f"{clause}ORDER BY created_at"
    ).fetchall()
    return [Project(**dict(row)) for row in rows]


def rename(conn: sqlite3.Connection, project_id: str, name: str) -> Project:
    conn.execute("UPDATE projects SET name = ? WHERE id = ?", (name, project_id))
    conn.commit()
    return get(conn, project_id)


def set_description(conn: sqlite3.Connection, project_id: str, description: str) -> Project:
    conn.execute(
        "UPDATE projects SET description = ? WHERE id = ?", (description.strip() or None, project_id)
    )
    conn.commit()
    return get(conn, project_id)


def set_color(conn: sqlite3.Connection, project_id: str, color: str | None) -> Project:
    conn.execute("UPDATE projects SET color = ? WHERE id = ?", (color or None, project_id))
    conn.commit()
    return get(conn, project_id)


def effective_color(project: Project) -> str:
    # A colour set by hand wins; otherwise a STABLE default from the project
    # id -- zlib.crc32 on purpose instead of Python's hash() (salted per
    # process via PYTHONHASHSEED, so different after every restart). Always
    # returns #rrggbb (never hsl(...)), so the same value works both as a CSS
    # custom property and as an <input type="color"> value.
    if project.color:
        return project.color
    hue = zlib.crc32(project.id.encode()) % 360
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.45, 0.55)  # hls_to_rgb: h, l, s -- not h, s, l
    return "#{:02x}{:02x}{:02x}".format(round(r * 255), round(g * 255), round(b * 255))


def contrast_color(color_hex: str) -> str:
    # Simple, deterministic YIQ brightness heuristic (not a full WCAG contrast
    # calculation) -- enough to keep a one-letter text readable on any
    # background colour (also one a person picked), see the icon bar.
    value = color_hex.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    yiq = (r * 299 + g * 587 + b * 114) / 1000
    return "#000000" if yiq >= 128 else "#ffffff"


def archive(conn: sqlite3.Connection, project_id: str) -> Project:
    archived_at = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE projects SET archived_at = ? WHERE id = ?", (archived_at, project_id))
    conn.commit()
    return get(conn, project_id)


def restore(conn: sqlite3.Connection, project_id: str) -> Project:
    conn.execute("UPDATE projects SET archived_at = NULL WHERE id = ?", (project_id,))
    conn.commit()
    return get(conn, project_id)


def delete_permanently(conn: sqlite3.Connection, storage: Storage, project_id: str) -> None:
    # Trash and GDPR Art. 17: a deliberate exception to "never delete", so
    # only possible from the trash. Full cascading delete -- files and threads
    # are archived/trashed along the way instead of asking the caller to do it
    # one by one: the guard against accidents is "the PROJECT must be
    # archived", not every single file/thread in it.
    project = get(conn, project_id)
    if project is None:
        raise KeyError(f"No project with id={project_id!r}")
    if project.archived_at is None:
        raise ValueError(
            f"Project {project_id!r} must be archived before it can be deleted permanently"
        )
    for file in storage.files_for_project(project_id, include_archived=True):
        if file.archived_at is None:
            storage.archive(file.id)
        storage.delete_permanently(file.id)
        index_module.delete_chunks_for_file(conn, file.id)
    for thread in threads_module.list_for_project(conn, project_id, include_deleted=True):
        if thread.deleted_at is None:
            threads_module.trash(conn, thread.id)
        threads_module.delete_permanently(conn, thread.id)
    conn.execute("DELETE FROM project_members WHERE project_id = ?", (project_id,))
    conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    conn.commit()
