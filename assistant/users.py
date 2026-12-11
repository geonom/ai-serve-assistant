"""User and membership repository (multi-user operation).
Tailscale or the gateway's identity says who a person is (see assistant/web/auth.py); this module only manages who
has which role in which project."""
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from assistant import projects as projects_module

ROLES = {"editor", "owner"}
DASHBOARD_MODULES = ("activity", "projects", "tasks")


def display_name_from_login(tailscale_login: str) -> str:
    # UX finding: the display name used to be set 1:1 to the raw Tailscale login -- the members page then read
    # "alice@example.com (alice@example.com) -- owner". A rough but side-effect-free guess from the local part, no
    # configuration or credentials needed.
    local_part = tailscale_login.split("@", 1)[0]
    words = [w for w in re.split(r"[._-]+", local_part) if w]
    if not words:
        return tailscale_login
    return " ".join(w.capitalize() for w in words)


@dataclass(frozen=True)
class User:
    id: str
    tailscale_login: str | None
    display_name: str
    created_at: str
    deactivated_at: str | None
    # Only for synthetic bypass users (admin session, auth mode "none") -- a real row read from the users table
    # never has this set.
    is_admin: bool = False
    # Start page: NULL = first visit. Irrelevant for bypass users -- the start page route checks it only for users
    # that are not is_admin.
    onboarding_seen_at: str | None = None


@dataclass(frozen=True)
class DashboardModule:
    module: str
    visible: bool
    position: int


def find_by_tailscale_login(conn: sqlite3.Connection, tailscale_login: str) -> User | None:
    row = conn.execute(
        "SELECT id, tailscale_login, display_name, created_at, deactivated_at, onboarding_seen_at "
        "FROM users WHERE tailscale_login = ?",
        (tailscale_login,),
    ).fetchone()
    return User(**dict(row)) if row else None


def _read_user(conn: sqlite3.Connection, user_id: str) -> User:
    row = conn.execute(
        "SELECT id, tailscale_login, display_name, created_at, deactivated_at, onboarding_seen_at "
        "FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"No user with id={user_id!r}")
    return User(**dict(row))


def find_by_sub(conn: sqlite3.Connection, sub: str) -> User | None:
    row = conn.execute(
        "SELECT id, tailscale_login, display_name, created_at, deactivated_at, onboarding_seen_at "
        "FROM users WHERE sub = ?",
        (sub,),
    ).fetchone()
    return User(**dict(row)) if row else None


def get(conn: sqlite3.Connection, user_id: str) -> User:
    """KeyError when the person doesn't exist."""
    return _read_user(conn, user_id)


def all_active(conn: sqlite3.Connection) -> list[User]:
    rows = conn.execute(
        "SELECT id, tailscale_login, display_name, created_at, deactivated_at, onboarding_seen_at "
        "FROM users WHERE deactivated_at IS NULL ORDER BY display_name",
    ).fetchall()
    return [User(**dict(r)) for r in rows]


def find_or_create_for_person(
    conn: sqlite3.Connection, sub: str, display_name: str, *, is_owner: bool, owner_login: str | None
) -> User:
    """Account for the identity (assistant/web/identity.py): found by `sub`. The first time, the owner takes over
    their earlier account from the Tailscale days (by their Tailscale login) with its projects -- only the owner,
    and only an account that has no `sub` yet."""
    existing = find_by_sub(conn, sub)
    if existing is not None:
        return existing
    if is_owner and owner_login:
        row = conn.execute("SELECT id FROM users WHERE tailscale_login = ? AND sub IS NULL", (owner_login,)).fetchone()
        if row:
            conn.execute("UPDATE users SET sub = ? WHERE id = ?", (sub, row["id"]))
            conn.commit()
            return _read_user(conn, row["id"])
    return _create(conn, None, display_name or "Me", sub)


def find_or_create_for_tailscale_login(
    conn: sqlite3.Connection, tailscale_login: str, display_name: str
) -> User:
    existing = find_by_tailscale_login(conn, tailscale_login)
    if existing is not None:
        return existing
    return _create(conn, tailscale_login, display_name, None)


def _create(conn: sqlite3.Connection, tailscale_login: str | None, display_name: str, sub: str | None) -> User:
    user_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO users (id, tailscale_login, display_name, created_at, sub) VALUES (?, ?, ?, ?, ?)",
        (user_id, tailscale_login, display_name, created_at, sub),
    )
    # Onboarding: the first visit automatically creates a personal project owned by the new person.
    project = projects_module.create(conn, name=f"{display_name} (personal)", kind="personal")
    add_member(conn, project.id, user_id, role="owner")

    return User(
        id=user_id, tailscale_login=tailscale_login, display_name=display_name,
        created_at=created_at, deactivated_at=None,
    )


def role_in_project(conn: sqlite3.Connection, user_id: str, project_id: str) -> str | None:
    row = conn.execute(
        "SELECT role FROM project_members WHERE project_id = ? AND user_id = ?",
        (project_id, user_id),
    ).fetchone()
    return row["role"] if row else None


def is_member(conn: sqlite3.Connection, user_id: str, project_id: str) -> bool:
    return role_in_project(conn, user_id, project_id) is not None


def is_owner(conn: sqlite3.Connection, user_id: str, project_id: str) -> bool:
    return role_in_project(conn, user_id, project_id) == "owner"


def add_member(conn: sqlite3.Connection, project_id: str, user_id: str, role: str) -> None:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role!r}")
    conn.execute(
        "INSERT INTO project_members (project_id, user_id, role) VALUES (?, ?, ?) "
        "ON CONFLICT (project_id, user_id) DO UPDATE SET role = excluded.role",
        (project_id, user_id, role),
    )
    conn.commit()


def remove_member(conn: sqlite3.Connection, project_id: str, user_id: str) -> None:
    conn.execute(
        "DELETE FROM project_members WHERE project_id = ? AND user_id = ?",
        (project_id, user_id),
    )
    conn.commit()


def list_members(conn: sqlite3.Connection, project_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT u.id, u.display_name, u.tailscale_login, pm.role FROM project_members pm "
        "JOIN users u ON u.id = pm.user_id WHERE pm.project_id = ? ORDER BY u.display_name",
        (project_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def projects_for_user(conn: sqlite3.Connection, user_id: str) -> list[projects_module.Project]:
    rows = conn.execute(
        "SELECT p.id, p.name, p.kind, p.created_at, p.archived_at FROM projects p "
        "JOIN project_members pm ON pm.project_id = p.id WHERE pm.user_id = ? "
        "ORDER BY p.created_at",
        (user_id,),
    ).fetchall()
    return [projects_module.Project(**dict(row)) for row in rows]


def get_dashboard_settings(conn: sqlite3.Connection, user_id: str) -> list[DashboardModule]:
    rows = conn.execute(
        "SELECT module, visible, position FROM dashboard_settings "
        "WHERE user_id = ? ORDER BY position",
        (user_id,),
    ).fetchall()
    if not rows:
        return [
            DashboardModule(module=module, visible=True, position=i)
            for i, module in enumerate(DASHBOARD_MODULES)
        ]
    return [DashboardModule(module=r["module"], visible=bool(r["visible"]), position=r["position"]) for r in rows]


def set_dashboard_settings(
    conn: sqlite3.Connection, user_id: str, modules: list[DashboardModule]
) -> None:
    conn.execute("DELETE FROM dashboard_settings WHERE user_id = ?", (user_id,))
    conn.executemany(
        "INSERT INTO dashboard_settings (user_id, module, visible, position) "
        "VALUES (?, ?, ?, ?)",
        [(user_id, m.module, int(m.visible), m.position) for m in modules],
    )
    conn.commit()


def move_dashboard_module(
    conn: sqlite3.Connection, user_id: str, module: str, direction: str
) -> None:
    # UX finding: a free number field per module was confusing and invited duplicate or gappy values. Works on the
    # read, sorted order (not the stored raw values) and writes it back as a clean 0..n-1 sequence -- which also
    # heals any old, untidy values.
    modules = get_dashboard_settings(conn, user_id)
    index = next((i for i, m in enumerate(modules) if m.module == module), None)
    if index is None:
        return
    target = index - 1 if direction == "up" else index + 1
    if 0 <= target < len(modules):
        modules[index], modules[target] = modules[target], modules[index]
    new = [
        DashboardModule(module=m.module, visible=m.visible, position=i)
        for i, m in enumerate(modules)
    ]
    set_dashboard_settings(conn, user_id, new)


def set_display_name(conn: sqlite3.Connection, user_id: str, display_name: str) -> User:
    conn.execute("UPDATE users SET display_name = ? WHERE id = ?", (display_name, user_id))
    conn.commit()
    return _read_user(conn, user_id)


def finish_onboarding(conn: sqlite3.Connection, user_id: str) -> User:
    onboarding_seen_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE users SET onboarding_seen_at = ? WHERE id = ?", (onboarding_seen_at, user_id)
    )
    conn.commit()
    return _read_user(conn, user_id)
