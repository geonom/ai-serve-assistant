import pytest
from httpx import ASGITransport, AsyncClient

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


async def test_first_visit_shows_onboarding(unified_client):
    resp = await unified_client.get("/", headers=_login_header("alice@example.com"))
    assert "Got it" in resp.text
    assert "personal project" in resp.text


async def test_onboarding_done_shows_dashboard_afterwards(unified_client, conn):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)

    dismiss_resp = await unified_client.post("/onboarding/done", headers=headers)
    assert dismiss_resp.status_code == 200
    assert "Got it" not in dismiss_resp.text

    second_visit = await unified_client.get("/", headers=headers)
    assert "Overview" in second_visit.text
    assert "Customize dashboard" in second_visit.text


async def test_test_mode_never_sees_onboarding(client):
    resp = await client.get("/")
    assert "Got it" not in resp.text
    assert "Overview" in resp.text


async def test_admin_never_sees_onboarding(unified_client):
    resp = await unified_client.get("/", headers=_login_header("owner@test"))     # the owner is admin
    assert "Got it" not in resp.text
    assert "Overview" in resp.text


async def test_activity_appears_after_file_upload(unified_client, conn):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    await unified_client.post("/onboarding/done", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    project = users_module.projects_for_user(conn, alice.id)[0]

    upload_resp = await unified_client.post(
        f"/projects/{project.id}/files", files={"file": ("a.txt", b"hello", "text/plain")},
        headers=headers,
    )
    assert upload_resp.status_code == 200

    start_resp = await unified_client.get("/", headers=headers)
    assert "uploaded a.txt" in start_resp.text


async def test_dashboard_settings_hiding_takes_effect(unified_client, conn):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    await unified_client.post("/onboarding/done", headers=headers)

    save_resp = await unified_client.post(
        "/dashboard/settings",
        data={
            "position_activity": "0", "position_projects": "1", "position_tasks": "2",
            # visible_projects deliberately left out -> checkbox unticked
            "visible_activity": "on", "visible_tasks": "on",
        },
        headers=headers,
    )
    assert save_resp.status_code == 200
    assert "Customize dashboard" in save_resp.text
    assert "Your projects" not in save_resp.text

    settings_resp = await unified_client.get("/dashboard/settings", headers=headers)
    assert settings_resp.status_code == 200
