import pytest
from httpx import ASGITransport, AsyncClient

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


async def test_404_shows_html_instead_of_json(client):
    resp = await client.get("/projects/does-not-exist")

    assert resp.status_code == 404
    assert "text/html" in resp.headers["content-type"]
    assert "Not found" in resp.text
    assert "Back to the overview" in resp.text
    # No raw JSON in the body any more
    assert '{"detail"' not in resp.text


async def test_401_shows_html_without_identity(unified_client):
    resp = await unified_client.get("/")

    assert resp.status_code == 401
    assert "text/html" in resp.headers["content-type"]
    assert "Not signed in" in resp.text


async def test_403_shows_html_with_detail_text(unified_client, conn):
    from assistant import projects as projects_module
    from assistant import users as users_module

    headers = {"X-Test-Person": "alice@example.com"}
    await unified_client.get("/", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="editor")

    resp = await unified_client.get(f"/projects/{project.id}/members", headers=headers)

    assert resp.status_code == 403
    assert "No access" in resp.text
    assert "Only owners may manage members" in resp.text


async def test_error_page_has_navigation(client):
    resp = await client.get("/projects/does-not-exist")

    assert 'href="/"' in resp.text
    assert "Settings" in resp.text


async def test_error_page_with_hx_request_returns_only_fragment(client, storage, project):
    # Found live: an error in the middle of an htmx request (e.g. a file upload conflict) used to return the FULL
    # page (icon rail + sidebar), which was then swapped into the context list via outerHTML -- that duplicated the
    # whole navigation in the DOM.
    storage.new_file(project.id, path="", name="a.txt", content=b"1")

    r = await client.post(
        f"/projects/{project.id}/files",
        files={"file": ("a.txt", b"2", "text/plain")},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 409
    assert "<html" not in r.text
    assert "icon-rail" not in r.text
    assert "already exists" in r.text
