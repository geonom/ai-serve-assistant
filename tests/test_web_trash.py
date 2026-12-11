import pytest
from httpx import ASGITransport, AsyncClient

from assistant import deletion_log as deletion_log_module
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


async def _project_with_owner_and_editor(conn, unified_client):
    headers_alice = _login_header("alice@example.com")
    headers_bob = _login_header("bob@example.com")
    await unified_client.get("/", headers=headers_alice)
    await unified_client.get("/", headers=headers_bob)
    alice = users_module.find_by_sub(conn, "alice@example.com")
    bob = users_module.find_by_sub(conn, "bob@example.com")

    project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, project.id, alice.id, role="owner")
    users_module.add_member(conn, project.id, bob.id, role="editor")
    return project, headers_alice, headers_bob


async def test_editor_may_trash_and_restore_message(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    t = threads_module.create(conn, project.id, title="Chat")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")

    trash_resp = await unified_client.post(
        f"/threads/{t.id}/messages/{m.id}/trash", headers=headers_bob,
    )
    assert trash_resp.status_code == 200

    restore_resp = await unified_client.post(
        f"/threads/{t.id}/messages/{m.id}/restore", headers=headers_bob,
    )
    assert restore_resp.status_code == 200


async def test_editor_may_not_delete_message_permanently(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    t = threads_module.create(conn, project.id, title="Chat")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")
    threads_module.trash_message(conn, m.id)

    resp = await unified_client.post(
        f"/threads/{t.id}/messages/{m.id}/delete", headers=headers_bob,
    )

    assert resp.status_code == 403


async def test_owner_may_delete_message_permanently(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    t = threads_module.create(conn, project.id, title="Chat")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")
    threads_module.trash_message(conn, m.id)

    resp = await unified_client.post(
        f"/threads/{t.id}/messages/{m.id}/delete", headers=headers_alice,
    )

    assert resp.status_code == 200
    assert threads_module.list_messages(conn, t.id, include_deleted=True) == []
    entries = deletion_log_module.list_all(conn)
    assert any(e.kind == "message" and e.entity_id == m.id for e in entries)


async def test_owner_may_delete_thread_permanently(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    t = threads_module.create(conn, project.id, title="Chat")

    editor_resp = await unified_client.post(f"/threads/{t.id}/delete", headers=headers_bob)
    assert editor_resp.status_code == 403

    threads_module.trash(conn, t.id)
    resp = await unified_client.post(f"/threads/{t.id}/delete", headers=headers_alice)

    assert resp.status_code == 200
    assert threads_module.get(conn, t.id) is None


async def test_editor_may_trash_file_owner_deletes_permanently(
    conn, unified_client, storage,
):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")

    trash_resp = await unified_client.post(
        f"/projects/{project.id}/files/{file.id}/trash", headers=headers_bob,
    )
    assert trash_resp.status_code == 200

    delete_editor_resp = await unified_client.post(
        f"/projects/{project.id}/files/{file.id}/delete", headers=headers_bob,
    )
    assert delete_editor_resp.status_code == 403

    delete_owner_resp = await unified_client.post(
        f"/projects/{project.id}/files/{file.id}/delete", headers=headers_alice,
    )
    assert delete_owner_resp.status_code == 200
    with pytest.raises(KeyError):
        storage.get_file(file.id)


async def test_indexed_file_can_be_deleted_permanently(conn, unified_client, storage):
    # Found live: doc_chunks.file_id has a FOREIGN KEY on files(id) (PRAGMA foreign_keys=ON). delete_permanently()
    # used to delete the files row WHILE the route cleared the doc_chunks only AFTERWARDS -- for every indexed file
    # that failed with an IntegrityError.
    from assistant.knowledge import index as index_module

    project, headers_alice, _ = await _project_with_owner_and_editor(conn, unified_client)
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1")
    index_module.save_chunk(
        conn, file.id, ordinal=0, text="Content", location={}, embedding=[0.1, 0.2], embedding_model="test",
    )

    trash_resp = await unified_client.post(
        f"/projects/{project.id}/files/{file.id}/trash", headers=headers_alice,
    )
    assert trash_resp.status_code == 200

    delete_resp = await unified_client.post(
        f"/projects/{project.id}/files/{file.id}/delete", headers=headers_alice,
    )

    assert delete_resp.status_code == 200
    with pytest.raises(KeyError):
        storage.get_file(file.id)
    assert index_module.chunks_for_file(conn, file.id) == []


async def test_owner_may_trash_and_delete_project_permanently(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)

    editor_resp = await unified_client.post(
        f"/projects/{project.id}/trash", headers=headers_bob,
    )
    assert editor_resp.status_code == 200  # every member may move it to the trash

    delete_editor_resp = await unified_client.post(
        f"/projects/{project.id}/delete", headers=headers_bob,
    )
    assert delete_editor_resp.status_code == 403

    delete_owner_resp = await unified_client.post(
        f"/projects/{project.id}/delete", headers=headers_alice,
    )
    assert delete_owner_resp.status_code == 200
    assert projects_module.get(conn, project.id) is None


async def test_admin_may_delete_permanently_across_projects(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)
    projects_module.archive(conn, project.id)

    resp = await unified_client.post(f"/projects/{project.id}/delete", headers=_login_header("owner@test"))

    assert resp.status_code == 200
    assert projects_module.get(conn, project.id) is None


async def test_deletion_log_only_for_admin(conn, unified_client):
    project, headers_alice, headers_bob = await _project_with_owner_and_editor(conn, unified_client)

    owner_resp = await unified_client.get("/admin/deletion-log", headers=headers_alice)
    assert owner_resp.status_code == 403

    admin_resp = await unified_client.get("/admin/deletion-log", headers=_login_header("owner@test"))   # owner = admin
    assert admin_resp.status_code == 200


async def test_deletion_log_reachable_in_test_mode(client):
    # The `client` fixture (conftest.py) uses the test mode -- the implicit user is is_admin=True there, consistent
    # with "everything belongs to them".
    resp = await client.get("/admin/deletion-log")
    assert resp.status_code == 200
