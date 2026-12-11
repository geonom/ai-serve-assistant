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


async def test_project_create_with_hx_request_returns_sidebar_fragment_without_redirect(client):
    r = await client.post(
        "/projects", data={"name": "Zebra crossing", "kind": "personal"}, headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert 'class="project-sidebar"' in r.text
    assert "Zebra crossing" in r.text
    # Regression guard: the project just created must already appear in the OOB icon rail of the same response (as
    # its own letter icon "Z"), not only after a second request.
    assert 'id="icon-rail"' in r.text
    assert 'title="Zebra crossing"' in r.text


async def test_project_create_without_hx_request_stays_redirect(client):
    r = await client.post("/projects", data={"name": "Other project", "kind": "personal"})

    assert r.status_code == 200  # httpx follows the 303 automatically (follow_redirects)
    assert "Other project" in r.text


async def test_settings_with_hx_request_returns_only_fragment(client):
    r = await client.get("/settings", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "<html" not in r.text
    assert 'value="20"' in r.text


async def test_settings_save_with_hx_request_invalid_value_gives_200_with_error(client, conn):
    # By default htmx does NOT swap on 4xx answers (deliberately left so, other places such as a silent 404 for a
    # stale project link rely on it) -- the error message would stay invisible if it came with status 400. So only
    # the HX branch falls back to 200, the non-HX path stays at 400.
    r = await client.post(
        "/settings",
        data={"max_steps": -1, "plan_threshold": 5, "repeat_threshold": 3},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert 'value="-1"' in r.text
    from assistant import settings as settings_module

    assert settings_module.get(conn).max_steps == 20  # unchanged


async def test_dashboard_settings_with_hx_request_returns_only_fragment(client):
    r = await client.get("/dashboard/settings", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "<html" not in r.text


async def test_dashboard_module_move_with_hx_request_returns_fragment(client):
    r = await client.post(
        "/dashboard/settings/tasks/move", data={"direction": "up"},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text


async def test_display_name_save_with_hx_request_returns_fragment_without_redirect(conn, unified_client):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    await unified_client.post("/onboarding/done", headers=headers)

    r = await unified_client.post(
        "/settings/display-name", data={"display_name": "Alice A."},
        headers={**headers, "HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert 'value="Alice A."' in r.text
    alice = users_module.find_by_sub(conn, "alice@example.com")
    assert alice.display_name == "Alice A."


async def test_display_name_save_without_hx_request_stays_redirect(conn, unified_client):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    await unified_client.post("/onboarding/done", headers=headers)

    r = await unified_client.post(
        "/settings/display-name", data={"display_name": "Alice B."}, headers=headers,
    )

    assert r.status_code == 200  # httpx follows the 303
    assert 'value="Alice B."' in r.text
