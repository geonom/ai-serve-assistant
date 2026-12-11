import pytest
from httpx import ASGITransport, AsyncClient

from assistant import projects as projects_module
from assistant import tasks as tasks_module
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


async def test_thread_view_with_hx_request_returns_only_fragment(client, conn, project):
    t = threads_module.create(conn, project.id, title="My conversation")

    r = await client.get(f"/threads/{t.id}", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "My conversation" in r.text
    assert "<html" not in r.text
    assert "<body" not in r.text


async def test_thread_view_without_hx_request_returns_full_page(client, conn, project):
    t = threads_module.create(conn, project.id, title="My conversation")

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200
    assert "<html" in r.text
    assert "My conversation" in r.text


async def test_project_view_with_hx_request_returns_only_sidebar_fragment(client, project):
    # The icon rail now swaps only #project-sidebar-area -- the answer must not bring a full page (and with it a new
    # tab area), otherwise open tabs would fall out of the DOM on a click on a project icon.
    r = await client.get(f"/projects/{project.id}", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "<html" not in r.text
    assert 'class="project-sidebar"' in r.text
    assert project.name in r.text


async def test_project_view_with_hx_request_contains_icon_rail_oob_swap(client, project):
    r = await client.get(f"/projects/{project.id}", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert 'id="icon-rail"' in r.text
    assert 'hx-swap-oob="true"' in r.text
    assert f'href="/projects/{project.id}" class="icon-project active"' in r.text


async def test_project_view_without_hx_request_returns_full_page(client, project):
    r = await client.get(f"/projects/{project.id}")

    assert r.status_code == 200
    assert "<html" in r.text
    assert project.name in r.text


async def test_project_view_unknown_id_with_hx_request_gives_404(client):
    r = await client.get("/projects/does-not-exist", headers={"HX-Request": "true"})

    assert r.status_code == 404


async def test_start_with_hx_request_returns_only_fragment(client, project):
    r = await client.get("/", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "<html" not in r.text
    assert "Overview" in r.text


async def test_start_without_hx_request_returns_full_page(client):
    r = await client.get("/")

    assert r.status_code == 200
    assert "<html" in r.text
    assert "Overview" in r.text


async def test_start_with_hx_request_has_no_initial_tab_markup(client):
    # The dashboard is no longer a tab (overlay rebuild) -- an HX answer of "/" must not contain any
    # data-tab-id/-type/-title attributes, otherwise tabs.js would try to open it as a tab after all.
    r = await client.get("/", headers={"HX-Request": "true"})

    assert "data-tab-id" not in r.text
    assert "Overview" in r.text


async def test_start_without_hx_request_has_no_initial_tab_markup(client):
    # Found live: the FULL page load of "/" (base.html, not the HX overlay variant) still set an initial_tab with
    # type="dashboard" -- opening the root URL directly created a permanent "Overview" dummy tab in the tab bar,
    # although the dashboard is no tab any more since the overlay rebuild. tabs.js registered this dummy as a real
    # tab on DOMContentLoaded (without projectId, without a reloadable URL) -- that confused the tab grouping/sorting
    # as soon as a real project was opened afterwards.
    r = await client.get("/")

    assert "data-tab-id" not in r.text
    assert "Overview" in r.text


async def test_icon_rail_home_is_plain_link_without_hx_attributes(client):
    # Home switches on the client between "open the overview" and "close the overlay" (arrow), depending on whether
    # the overlay is open -- so the click runs entirely through tabs.js (htmx.ajax() by hand), no declarative hx-get
    # any more that would otherwise compete with the own click handling. href stays as a fallback (no JS,
    # right-click new tab).
    r = await client.get("/")

    assert 'href="/" class="icon-project icon-home" title="Overview">🏠</a>' in r.text
    assert 'class="icon-project icon-home" hx-get' not in r.text


async def test_icon_rail_new_project_icon_has_overlay_hx_attributes(client):
    r = await client.get("/")

    assert 'class="icon-project icon-new" title="New project" hx-get="/"' in r.text


async def test_icon_rail_settings_has_overlay_hx_attributes(client):
    r = await client.get("/")

    assert 'hx-get="/settings" hx-target="#overlay-content" hx-swap="innerHTML"' in r.text


async def test_icon_rail_project_link_has_hx_attributes(client, project):
    r = await client.get("/")

    assert f'hx-get="/projects/{project.id}"' in r.text
    assert 'hx-target="#project-sidebar-area"' in r.text
    assert 'hx-swap="innerHTML"' in r.text
    assert 'hx-push-url="true"' in r.text


async def test_project_description_with_hx_request_returns_fragment(client, project):
    r = await client.get(f"/projects/{project.id}/description", headers={"HX-Request": "true"})

    assert r.status_code == 200
    assert "<html" not in r.text
    assert project.name in r.text


async def test_project_description_without_hx_request_returns_full_page(client, project):
    r = await client.get(f"/projects/{project.id}/description")

    assert r.status_code == 200
    assert "<html" in r.text


async def test_tasks_tab_reachable_and_shows_tasks(client, conn, project):
    tasks_module.create(conn, project.id, title="Write report", created_by_display_name="Local")

    r = await client.get(f"/projects/{project.id}/tasks")

    assert r.status_code == 200
    assert "Write report" in r.text


async def test_conversations_tab_reachable_and_shows_threads(client, conn, project):
    threads_module.create(conn, project.id, title="My chat")

    r = await client.get(f"/projects/{project.id}/conversations")

    assert r.status_code == 200
    assert "My chat" in r.text


async def test_description_tab_reachable(client, project):
    r = await client.get(f"/projects/{project.id}/description")

    assert r.status_code == 200
    assert project.name in r.text


async def test_description_save(client, project):
    r = await client.post(
        f"/projects/{project.id}/description", data={"description": "What this is about."},
    )

    assert r.status_code == 200
    assert "What this is about." in r.text


async def test_project_rename(client, project):
    r = await client.post(f"/projects/{project.id}/rename", data={"name": "New name"})

    assert r.status_code == 200
    assert "New name" in r.text


async def test_description_forms_have_hx_post_attributes(client, project):
    # Addendum: without hx-post the forms still cause a full browser reload when submitted from an open description
    # tab, however dual-mode capable the route itself is -- htmx only intercepts forms with their own hx-post, no
    # hx-boost in use. Also applies to the colour section (otherwise it would be a freshly built instance of exactly
    # the same mistake).
    r = await client.get(f"/projects/{project.id}/description")

    assert f'hx-post="/projects/{project.id}/rename"' in r.text
    assert f'hx-post="/projects/{project.id}/description"' in r.text
    assert r.text.count(f'hx-post="/projects/{project.id}/color"') == 2
    assert r.text.count('hx-target="closest .tab-pane"') == 4


async def test_description_save_with_hx_request_returns_only_tab_pane_fragment(client, project):
    # Addendum: the same form used to reload fully when saved from an open description tab -- exactly the class of
    # error this round fixes.
    r = await client.post(
        f"/projects/{project.id}/description", data={"description": "What this is about."},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert "What this is about." in r.text


async def test_rename_with_hx_request_returns_only_tab_pane_fragment(client, project):
    r = await client.post(
        f"/projects/{project.id}/rename", data={"name": "New name"}, headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert "New name" in r.text


async def test_color_save(client, conn, project):
    r = await client.post(f"/projects/{project.id}/color", data={"color": "#ff8800"})

    assert r.status_code == 200
    assert 'value="#ff8800"' in r.text
    assert projects_module.get(conn, project.id).color == "#ff8800"


async def test_color_reset(client, conn, project):
    await client.post(f"/projects/{project.id}/color", data={"color": "#ff8800"})

    r = await client.post(f"/projects/{project.id}/color", data={"reset": "1"})

    assert r.status_code == 200
    assert projects_module.get(conn, project.id).color is None


async def test_color_unknown_project_gives_404(client):
    r = await client.post("/projects/does-not-exist/color", data={"color": "#ff8800"})
    assert r.status_code == 404


async def test_color_save_with_hx_request_updates_icon_rail_via_oob_swap(client, project):
    # Found live: the answer to a colour POST swaps only the description tab (hx-target="closest .tab-pane") -- the
    # colour did land in the database correctly (test_color_save proves it), but the coloured letter in the icon
    # rail kept the old colour until a manual reload. It looked like "can't save", although saving had long
    # succeeded -- request.state.sidebar_projects is loaded (as for "New project", see reload_sidebar_projects())
    # BEFORE the route body; without an out-of-band swap the icon rail sees the new colour only on the next full
    # page load.
    r = await client.post(
        f"/projects/{project.id}/color", data={"color": "#123456"}, headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert 'id="icon-rail"' in r.text
    assert 'hx-swap-oob="true"' in r.text
    assert "--icon-color: #123456" in r.text


async def test_editor_may_not_set_color(conn, unified_client):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="editor")

    r = await unified_client.post(
        f"/projects/{project.id}/color", data={"color": "#ff8800"}, headers=headers,
    )

    assert r.status_code == 403


async def test_tasks_tab_unknown_project_gives_404(client):
    r = await client.get("/projects/does-not-exist/tasks")
    assert r.status_code == 404


async def test_conversations_tab_unknown_project_gives_404(client):
    r = await client.get("/projects/does-not-exist/conversations")
    assert r.status_code == 404


async def test_description_tab_unknown_project_gives_404(client):
    r = await client.get("/projects/does-not-exist/description")
    assert r.status_code == 404


async def test_thread_rename(client, conn, project):
    t = threads_module.create(conn, project.id, title="Old")

    r = await client.post(f"/threads/{t.id}/rename", data={"title": "New title"})

    assert r.status_code == 200
    assert "New title" in r.text


async def test_editor_may_not_rename_project(conn, unified_client):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="editor")

    r = await unified_client.post(
        f"/projects/{project.id}/rename", data={"name": "Renamed"}, headers=headers,
    )

    assert r.status_code == 403


async def test_editor_may_not_set_description(conn, unified_client):
    headers = _login_header("alice@example.com")
    await unified_client.get("/", headers=headers)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="editor")

    r = await unified_client.post(
        f"/projects/{project.id}/description", data={"description": "Text"}, headers=headers,
    )

    assert r.status_code == 403
