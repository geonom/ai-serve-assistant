import pytest
from httpx import ASGITransport, AsyncClient

from assistant import projects as projects_module
from assistant import threads as threads_module
from assistant import users as users_module
from assistant.web.app import create_app


@pytest.fixture
def unified_app(conn, storage, fake_llm, fake_media, unified_identity):
    return create_app(
        conn, storage, fake_llm, fake_media,
        auth_mode="unified",
    )


@pytest.fixture
async def unified_client(unified_app):
    transport = ASGITransport(app=unified_app)
    async with AsyncClient(transport=transport, base_url="http://test", follow_redirects=True) as c:
        yield c


def _login_header(login: str) -> dict:
    return {"X-Test-Person": login}


async def test_missing_header_is_refused(unified_client):
    resp = await unified_client.get("/")
    assert resp.status_code == 401


async def test_valid_header_from_real_tailnet_peer_ip_is_accepted(unified_app):
    # Found live: `tailscale serve` does NOT proxy from 127.0.0.1 -- request.client.host is the requesting person's
    # real tailnet IP (e.g. 100.x.x.x), not the loopback address. A check for client.host == "127.0.0.1" therefore
    # wrongly refuses real, legitimate Tailscale requests.
    transport = ASGITransport(app=unified_app, client=("100.64.0.1", 0))
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.get("/", headers=_login_header("alice@example.com"))
    assert resp.status_code == 200


async def test_first_visit_creates_user_and_personal_project(unified_client, conn):
    resp = await unified_client.get("/", headers=_login_header("alice@example.com"))
    assert resp.status_code == 200

    alice = users_module.find_by_sub(conn, "alice@example.com")
    assert alice is not None
    assert len(users_module.projects_for_user(conn, alice.id)) == 1


async def test_foreign_project_without_membership_gives_404(unified_client, conn):
    foreign_project = projects_module.create(conn, name="Foreign", kind="personal")

    resp = await unified_client.get(
        f"/projects/{foreign_project.id}", headers=_login_header("alice@example.com")
    )

    assert resp.status_code == 404


async def test_editor_can_read_and_write_but_not_manage_members(unified_client, conn):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")

    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="editor")

    read_resp = await unified_client.get(f"/projects/{project.id}", headers=headers)
    assert read_resp.status_code == 200

    write_resp = await unified_client.post(
        f"/projects/{project.id}/threads", data={"title": "New"}, headers=headers,
    )
    assert write_resp.status_code == 200  # after the redirect: thread view

    members_resp = await unified_client.get(f"/projects/{project.id}/members", headers=headers)
    assert members_resp.status_code == 403


async def test_owner_can_add_and_remove_members(unified_client, conn):
    """Whoever has opened the assistant once can become a member (unified identity: no Tailscale login as free text
    any more)."""
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    await unified_client.get("/", headers=_login_header("bob@example.com"))
    alice = users_module.find_by_sub(conn, "alice@example.com")
    bob = users_module.find_by_sub(conn, "bob@example.com")

    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="owner")

    view = await unified_client.get(f"/projects/{project.id}/members", headers=headers)
    assert "bob@example.com" in view.text                       # offered for selection

    resp = await unified_client.post(
        f"/projects/{project.id}/members", data={"user_id": bob.id, "role": "editor"}, headers=headers,
    )
    assert resp.status_code == 200
    assert users_module.is_member(conn, bob.id, project.id)

    unknown = await unified_client.post(
        f"/projects/{project.id}/members", data={"user_id": "does-not-exist"}, headers=headers,
    )
    assert unknown.status_code == 400

    remove_resp = await unified_client.post(
        f"/projects/{project.id}/members/{bob.id}/remove", headers=headers,
    )
    assert remove_resp.status_code == 200
    assert not users_module.is_member(conn, bob.id, project.id)


async def test_the_owner_is_admin(unified_client, conn):
    foreign_project = projects_module.create(conn, name="Foreign", kind="personal")
    resp = await unified_client.get(f"/projects/{foreign_project.id}", headers=_login_header("owner@test"))
    assert resp.status_code == 200
    resp = await unified_client.get(f"/projects/{foreign_project.id}", headers=_login_header("alice@example.com"))
    assert resp.status_code == 404


async def test_there_is_no_separate_admin_login_any_more(unified_client):
    """Earlier: an own admin password with a cookie -- a second way in next to the identity. Removed."""
    assert (await unified_client.get("/admin/login")).status_code in (404, 401)
    assert (await unified_client.post("/admin/login", data={"password": "adminpassword"})).status_code in (404, 401)


async def test_without_identity_nobody(unified_client):
    assert (await unified_client.get("/")).status_code == 401


async def test_i1_no_access_to_foreign_thread_without_membership(unified_client, conn):
    headers_alice = _login_header("alice@example.com")
    headers_bob = _login_header("bob@example.com")
    await unified_client.get("/", headers=headers_alice)
    await unified_client.get("/", headers=headers_bob)
    alice = users_module.find_by_sub(conn, "alice@example.com")

    alice_project = projects_module.create(conn, name="Secret", kind="personal")
    users_module.add_member(conn, alice_project.id, alice.id, role="owner")
    thread = threads_module.create(conn, alice_project.id, title="Private")

    resp = await unified_client.get(f"/threads/{thread.id}", headers=headers_bob)

    assert resp.status_code == 404


async def test_test_mode_unchanged_without_header(client):
    # Regression guard: the test mode needs neither header nor cookie.
    resp = await client.get("/")
    assert resp.status_code == 200


# --- the real SDK, without a fake: the holes of the old "tailscale" mode are closed ---

@pytest.fixture
def real_app(conn, storage, fake_llm, fake_media, monkeypatch):
    monkeypatch.setenv("LLAMA_SERVE_OWNER_SUB", "owner-sub")
    monkeypatch.setenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN", "owner@github")
    monkeypatch.setenv("LLAMA_SERVE_LOCAL_HOSTS", "test")
    return create_app(conn, storage, fake_llm, fake_media, auth_mode="unified")


async def _get(app, peer, headers=None, host="test"):
    transport = ASGITransport(app=app, client=(peer, 50000))
    async with AsyncClient(transport=transport, base_url=f"http://{host}") as c:
        return await c.get("/", headers=headers or {})


async def test_real_owner_at_this_machine_takes_over_their_old_account(real_app, conn):
    old = users_module.find_or_create_for_tailscale_login(conn, "owner@github", "owner@github")
    assert (await _get(real_app, "127.0.0.1")).status_code == 200
    assert users_module.find_by_sub(conn, "owner-sub").id == old.id


async def test_real_tailscale_header_from_outside_is_nobody(real_app):
    """The old mode trusted this header from any address."""
    resp = await _get(real_app, "100.64.0.1", {"Tailscale-User-Login": "owner@github"})
    assert resp.status_code == 401


async def test_real_tailscale_serve_only_for_the_owner(real_app):
    assert (await _get(real_app, "127.0.0.1", {"Tailscale-User-Login": "owner@github"})).status_code == 200
    assert (await _get(real_app, "127.0.0.1", {"Tailscale-User-Login": "mallory@github"})).status_code == 401


async def test_real_foreign_host_is_nobody(real_app):
    """DNS rebinding: a foreign page whose name points to 127.0.0.1."""
    assert (await _get(real_app, "127.0.0.1", host="evil.example")).status_code == 401
