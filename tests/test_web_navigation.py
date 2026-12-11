from assistant import threads as threads_module


async def test_start_page_is_reachable(client):
    r = await client.get("/")

    assert r.status_code == 200
    assert "Assistant" in r.text


async def test_start_page_shows_existing_projects(client, project):
    r = await client.get("/")

    assert project.name in r.text


async def test_project_create_leads_to_project_page(client):
    r = await client.post("/projects", data={"name": "New project", "kind": "personal"})

    assert r.status_code == 200
    assert "New project" in r.text


async def test_project_page_shows_name(client, project):
    r = await client.get(f"/projects/{project.id}")

    assert r.status_code == 200
    assert project.name in r.text


async def test_project_page_unknown_id_gives_404(client):
    r = await client.get("/projects/does-not-exist")

    assert r.status_code == 404


async def test_thread_create_leads_to_thread_page(client, project):
    r = await client.post(f"/projects/{project.id}/threads", data={"title": "First conversation"})

    assert r.status_code == 200
    assert "First conversation" in r.text


async def test_thread_create_with_hx_request_returns_context_list_fragment(client, project):
    r = await client.post(
        f"/projects/{project.id}/threads", data={"title": "First conversation"},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert "First conversation" in r.text
    assert "<html" not in r.text
    assert 'data-context-list="conversations"' in r.text


async def test_thread_create_with_hx_request_updates_tab_badge_via_oob_swap(client, conn, project):
    # Found live: the counters in the segment tabs (conversations/files/tasks) live outside the .context-list
    # swapped by htmx -- without an out-of-band swap they stayed at the state of the last full page load after every
    # sidebar change.
    threads_module.create(conn, project.id, title="Existing")

    r = await client.post(
        f"/projects/{project.id}/threads", data={"title": "Second conversation"},
        headers={"HX-Request": "true"},
    )

    assert r.status_code == 200
    assert '<span id="badge-count-conversations" class="badge-count" hx-swap-oob="true">2</span>' in r.text


async def test_thread_create_with_hx_request_marks_new_tab_to_open_automatically(client, conn, project):
    # Before the switch to htmx, "New conversation" opened the new thread automatically through a full redirect --
    # that got lost with the htmx fragments (only an entry in the list, no tab). tabs.js reads these attributes on
    # the root element to open the tab on the client.
    r = await client.post(
        f"/projects/{project.id}/threads", data={"title": "New tab please"},
        headers={"HX-Request": "true"},
    )

    t = threads_module.list_for_project(conn, project.id)[0]

    assert r.status_code == 200
    assert f'data-new-tab-id="thread-{t.id}"' in r.text
    assert 'data-new-tab-type="conversation"' in r.text
    assert 'data-new-tab-title="New tab please"' in r.text
    assert f'data-new-tab-url="/threads/{t.id}"' in r.text


async def test_project_conversations_tab_shows_own_threads(client, conn, project):
    threads_module.create(conn, project.id, title="Visible thread")

    r = await client.get(f"/projects/{project.id}/conversations")

    assert "Visible thread" in r.text


async def test_thread_page_shows_title(client, conn, project):
    t = threads_module.create(conn, project.id, title="My conversation")

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200
    assert "My conversation" in r.text


async def test_thread_page_shows_existing_messages(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.add_message(conn, t.id, role="user", content="Hello world")

    r = await client.get(f"/threads/{t.id}")

    assert "Hello world" in r.text


async def test_thread_page_unknown_id_gives_404(client):
    r = await client.get("/threads/does-not-exist")

    assert r.status_code == 404
