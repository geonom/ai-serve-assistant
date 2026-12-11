import pytest
from httpx import ASGITransport, AsyncClient

from assistant import projects as projects_module
from assistant import tasks as tasks_module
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


async def _member_project(conn, unified_client, login="alice@example.com", role="editor"):
    headers = _login_header(login)
    await unified_client.get("/", headers=headers)
    await unified_client.post("/onboarding/done", headers=headers)
    u = users_module.find_by_sub(conn, login)
    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, u.id, role=role)
    return project, headers


async def test_editor_can_create_complete_delete_task(conn, unified_client):
    project, headers = await _member_project(conn, unified_client, role="editor")

    create_resp = await unified_client.post(
        f"/projects/{project.id}/tasks", data={"title": "Write report"}, headers=headers,
    )
    assert create_resp.status_code == 200
    assert "Write report" in create_resp.text

    task = tasks_module.for_project(conn, project.id)[0]

    done_resp = await unified_client.post(
        f"/projects/{project.id}/tasks/{task.id}/done", headers=headers,
    )
    assert done_resp.status_code == 200
    assert tasks_module.get(conn, task.id).done_at is not None

    back_resp = await unified_client.post(
        f"/projects/{project.id}/tasks/{task.id}/done", headers=headers,
    )
    assert back_resp.status_code == 200
    assert tasks_module.get(conn, task.id).done_at is None

    delete_resp = await unified_client.post(
        f"/projects/{project.id}/tasks/{task.id}/delete", headers=headers,
    )
    assert delete_resp.status_code == 200
    assert tasks_module.get(conn, task.id) is None


async def test_stranger_without_membership_gets_404(conn, unified_client):
    project = projects_module.create(conn, name="Foreign", kind="personal")

    resp = await unified_client.post(
        f"/projects/{project.id}/tasks", data={"title": "X"},
        headers=_login_header("mallory@example.com"),
    )

    assert resp.status_code == 404


async def test_completing_records_activity(conn, unified_client):
    project, headers = await _member_project(conn, unified_client, role="owner")
    await unified_client.post(
        f"/projects/{project.id}/tasks", data={"title": "Do the important thing"}, headers=headers,
    )
    task = tasks_module.for_project(conn, project.id)[0]

    await unified_client.post(f"/projects/{project.id}/tasks/{task.id}/done", headers=headers)

    dashboard_resp = await unified_client.get("/", headers=headers)
    assert "completed a task: Do the important thing" in dashboard_resp.text


async def test_dashboard_shows_open_task_across_projects(conn, unified_client):
    project, headers = await _member_project(conn, unified_client, role="owner")
    await unified_client.post(
        f"/projects/{project.id}/tasks", data={"title": "Still open"}, headers=headers,
    )

    resp = await unified_client.get("/", headers=headers)

    assert "Still open" in resp.text


async def test_test_mode_regression(client, conn, project):
    resp = await client.post(f"/projects/{project.id}/tasks", data={"title": "X"})
    assert resp.status_code == 200


async def test_task_create_with_hx_request_returns_context_list_fragment(client, project):
    r = await client.post(
        f"/projects/{project.id}/tasks", data={"title": "New task"},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "New task" in r.text
    assert "<html" not in r.text
    assert 'data-context-list="tasks"' in r.text


async def test_task_done_with_hx_request_returns_context_list_fragment(client, conn, storage, project):
    task = tasks_module.create(conn, project.id, title="X", created_by_display_name="Local")

    r = await client.post(
        f"/projects/{project.id}/tasks/{task.id}/done", headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert 'data-context-list="tasks"' in r.text


async def test_task_delete_with_hx_request_returns_context_list_fragment(client, conn, project):
    task = tasks_module.create(conn, project.id, title="Gets deleted", created_by_display_name="Local")

    r = await client.post(
        f"/projects/{project.id}/tasks/{task.id}/delete", headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "<html" not in r.text
    assert "Gets deleted" not in r.text
