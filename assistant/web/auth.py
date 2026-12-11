"""Who is the current user? The owner, at this machine or via Tailscale Serve (assistant/web/identity.py); Host/Origin
must name this machine (DNS rebinding, foreign pages).
Earlier there were separate ways (a blindly trusted Tailscale-User-Login header, a "none" mode in which everyone was
admin, an own admin password) -- removed, because every special way is a hole of its own. Admin is the owner.
This module only decides WHO the user is -- WHAT they may do is checked by assistant/users.py."""
import dataclasses
import os
import sqlite3

from fastapi import HTTPException, Request

from assistant import projects as projects_module
from assistant import users as users_module
from assistant.users import User
from assistant.web.identity import Unauthenticated, identify

APP_ID = "assistant"
# Tests only: an implicit user with every right. Cannot be switched on through the environment (assistant/app.py
# always sets "unified").
TEST_USER = User(
    id="local", tailscale_login=None, display_name="Local",
    created_at="", deactivated_at=None, is_admin=True,
)


async def current_user(request: Request) -> User:
    conn: sqlite3.Connection = request.app.state.conn
    auth_mode = request.app.state.auth_mode
    if auth_mode == "test_without_login":
        user = TEST_USER
    elif auth_mode == "unified":
        try:
            person = identify(dict(request.headers), request.client.host if request.client else None)
        except Unauthenticated:
            raise HTTPException(status_code=401, detail="Please sign in.")
        user = users_module.find_or_create_for_person(
            conn, person.sub, person.name or person.email or "",
            is_owner=person.is_owner, owner_login=os.environ.get("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN"))
        if user.deactivated_at is not None:
            raise HTTPException(status_code=403, detail="Account deactivated")
        if person.is_owner:
            user = dataclasses.replace(user, is_admin=True)
    else:
        raise RuntimeError(f"Unknown auth mode: {auth_mode!r}")

    request.state.user = user
    reload_sidebar_projects(request, conn, user)
    return user


def reload_sidebar_projects(request: Request, conn: sqlite3.Connection, user: User) -> None:
    # For the persistent left sidebar (quick project switch, visible on every page) -- filled here centrally instead
    # of in every route, since current_user runs for every authenticated route anyway.
    # A function of its own (not just inline in current_user()), because POST /projects creates a new project AFTER
    # this dependency -- without calling it again, the icon rail's OOB answer would not show the project just created.
    request.state.sidebar_projects = (
        projects_module.all(conn) if user.is_admin
        else users_module.projects_for_user(conn, user.id)
    )


def require_membership(conn: sqlite3.Connection, user: User, project_id: str) -> None:
    if user.is_admin:
        return
    if not users_module.is_member(conn, user.id, project_id):
        # 404, not 403 -- a project's existence is not revealed to non-members.
        raise HTTPException(status_code=404, detail="Project not found")


def require_owner(conn: sqlite3.Connection, user: User, project_id: str) -> None:
    if user.is_admin:
        return
    if not users_module.is_owner(conn, user.id, project_id):
        raise HTTPException(status_code=403, detail="Only owners may manage members")


def require_admin(user: User) -> None:
    # Stricter than require_owner: for cross-project views (e.g. the global deletion log), where "owner of this one
    # project" would be too broad. The implicit test user is is_admin anyway -- consistent with everything belonging
    # to them.
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin only")
