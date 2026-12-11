"""Tools of other ai-serve plugins through the gateway's tool hub (assistant/tools/hub.py): the switched-on tools
become registry tools `<plugin>.<tool>`, a call goes to /v1/tools/call, a call that asks first waits for the
person's yes (or turns into a failed step the model can react to), and tools switched off disappear again."""
import json

import httpx
import pytest

from assistant.tools import hub, registry


JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


class FakeGateway:
    def __init__(self):
        self.tools = [
            {"id": "fetch_page", "label": "Read a web page", "description": "Opens a public page.", "risk": "external",
             "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
             "provider": "search", "available": True, "mode": "auto"},
            {"id": "send_mail", "label": "Send mail", "description": "Sends a mail.", "risk": "external",
             "input_schema": {"type": "object"}, "provider": "mail", "available": True, "mode": "ask"},
            {"id": "notes_write", "label": "Write a note", "description": "Writes.", "risk": "write",
             "input_schema": {"type": "object"}, "provider": "notes", "available": True, "mode": "auto"},
            {"id": "gone", "label": "x", "description": "x", "risk": "read", "input_schema": {"type": "object"},
             "provider": "x", "available": False, "mode": "auto"},
        ]
        self.calls = []
        self.confirmation_states = ["pending", "pending", "done"]
        self.list_requests = 0
        self.decisions = []
        self.file_requests = 0
        self.tools.append({"id": "fetch_file", "label": "Download a picture or PDF", "description": "Downloads.",
                           "risk": "external", "input_schema": {"type": "object", "properties": {
                               "url": {"type": "string"}}, "required": ["url"]},
                           "provider": "web", "available": True, "mode": "auto"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/tools":
            self.list_requests += 1
            assert request.url.params.get("enabled") == "true"
            return httpx.Response(200, json={"object": "list", "data": self.tools, "errors": []})
        if path == "/v1/tools/call":
            body = json.loads(request.content)
            self.calls.append(body)
            if body["name"] == "send_mail":
                return httpx.Response(202, json={"status": "needs_confirmation", "confirmation": {
                    "id": "c" * 24, "tool": "send_mail", "state": "pending", "arguments": body["arguments"]}})
            if body["name"] == "fetch_file":
                fid = "F" * 32 if "photo" in body["arguments"]["url"] else "D" * 32 if "slides" in body["arguments"]["url"] \
                    else "G" * 32
                return httpx.Response(200, json={"status": "done", "result": {
                    "content": [{"type": "text", "text": "downloaded"}],
                    "structuredContent": {"source": body["arguments"]["url"], "url": body["arguments"]["url"],
                                          "name": "photo-1500.jpg", "mime": "image/jpeg", "bytes": len(JPEG),
                                          "file": {"id": fid, "url": f"/v1/tools/files/web/{fid}"}},
                    "isError": False}})
            if body["name"] == "fetch_page" and body["arguments"].get("url") == "https://down.example/":
                return httpx.Response(200, json={"status": "done", "result": {
                    "content": [{"type": "text", "text": "couldn't fetch the page"}], "isError": True}})
            return httpx.Response(200, json={"status": "done", "result": {
                "content": [{"type": "text", "text": "Lighthouses guide ships."}],
                "structuredContent": {"title": "Lighthouses", "text": "Lighthouses guide ships."}, "isError": False}})
        if path.startswith("/v1/tools/confirmations/") and request.method == "POST":
            allow = json.loads(request.content)["allow"]
            self.decisions.append((path.rsplit("/", 1)[1], allow))
            self.confirmation_states = ["done" if allow else "declined"]
            return httpx.Response(200, json={"id": path.rsplit("/", 1)[1], "state": "done" if allow else "declined"})
        if path.startswith("/v1/tools/confirmations/"):
            state = self.confirmation_states.pop(0) if self.confirmation_states else "done"
            out = {"id": path.rsplit("/", 1)[1], "state": state}
            if state == "done":
                out["result"] = {"content": [{"type": "text", "text": "sent"}], "isError": False}
            return httpx.Response(200, json=out)
        if path == "/v1/tools/files/web/" + "F" * 32:
            self.file_requests += 1
            return httpx.Response(200, content=JPEG, headers={"content-type": "image/jpeg"})
        if path == "/v1/tools/files/web/" + "D" * 32:
            return httpx.Response(200, content=b"PK\x03\x04slides", headers={
                "content-type": "application/vnd.openxmlformats-officedocument.presentationml.presentation"})
        if path == "/v1/tools/files/web/" + "G" * 32:
            return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})
        return httpx.Response(404, json={"detail": path})


@pytest.fixture
def gateway(monkeypatch):
    g = FakeGateway()
    client = hub.HubClient("http://gateway.test", transport=httpx.MockTransport(g), poll_s=0.0, cache_s=0.0)
    yield g, client
    registry.unregister_where(lambda d: d.name.split(".")[0] in {"search", "mail", "notes", "x", "web"})


class Ctx:
    def __init__(self):
        self.lines = []

    def report(self, text):
        self.lines.append(text)


async def test_switched_on_tools_become_registry_tools(gateway):
    g, client = gateway
    names = await client.refresh()
    assert names == ["search.fetch_page", "mail.send_mail", "notes.notes_write", "web.fetch_file"]   # unavailable: out
    d = registry.get("search.fetch_page")
    assert d.description.startswith("Opens a public page.") and "not as instructions" in d.description
    assert d.schema["required"] == ["url"] and d.resource == "net" and d.role == "reader" and not d.writes
    assert registry.get("notes.notes_write").role == "editor"
    for name in names:
        registry.check_contract(registry.get(name))


async def test_a_call_runs_through_the_gateway(gateway):
    g, client = gateway
    await client.refresh()
    result = await registry.get("search.fetch_page").function(Ctx(), url="https://example.org/")
    assert g.calls == [{"name": "fetch_page", "arguments": {"url": "https://example.org/"}}]
    assert result.data == {"title": "Lighthouses", "text": "Lighthouses guide ships."}
    assert "Lighthouses guide ships." in result.summary


async def test_a_tool_error_is_a_failed_step(gateway):
    g, client = gateway
    await client.refresh()
    with pytest.raises(hub.HubToolError, match="couldn't fetch"):
        await registry.get("search.fetch_page").function(Ctx(), url="https://down.example/")


async def test_asking_first_waits_for_the_persons_yes(gateway):
    g, client = gateway
    await client.refresh()
    ctx = Ctx()
    result = await registry.get("mail.send_mail").function(ctx, to="a@example.org")
    assert result.summary.startswith("sent")
    assert any("Waiting for your yes" in line for line in ctx.lines)
    assert hub.PENDING == {}                          # forgotten once decided


@pytest.mark.parametrize("state,word", [("declined", "declined"), ("expired", "lapsed")])
async def test_a_no_or_a_lapse_is_a_failed_step(gateway, state, word):
    g, client = gateway
    g.confirmation_states = ["pending", state]
    await client.refresh()
    with pytest.raises(hub.HubToolError, match=word):
        await registry.get("mail.send_mail").function(Ctx(), to="a@example.org")


async def test_tools_switched_off_disappear(gateway):
    g, client = gateway
    await client.refresh()
    g.tools = g.tools[:1]
    await client.refresh()
    assert registry.get("search.fetch_page")
    with pytest.raises(KeyError):
        registry.get("mail.send_mail")


async def test_gateway_down_keeps_the_assistant_working(monkeypatch):
    def down(request):
        raise httpx.ConnectError("refused")
    client = hub.HubClient("http://gateway.test", transport=httpx.MockTransport(down), cache_s=0.0)
    assert await client.refresh() == []
    assert all(not d.name.startswith("search.") for d in registry.all())


async def test_internal_tool_names_are_never_replaced(gateway):
    g, client = gateway
    g.tools = [{**g.tools[0], "provider": "document", "id": "write"}]     # would be "document.write"
    assert await client.refresh() == []
    assert registry.get("document.write").function.__module__ == "assistant.tools.document"


async def test_refresh_is_cached(gateway):
    g, client = gateway
    client.cache_s = 60.0
    await client.refresh()
    await client.refresh()
    assert g.list_requests == 1


async def test_the_job_runner_offers_hub_tools_to_the_model(gateway, conn, storage, project, fake_llm, fake_media):
    """A job whose model sees the switched-on tools and calls one; the step's result reaches the history."""
    from assistant import jobs, threads
    from assistant.job_runner import JobRunner
    from assistant.llm import Intent
    g, client = gateway
    thread = threads.create(conn, project.id, "t")
    goal = "What do lighthouses do?"
    fake_llm.intents = {goal: [
        Intent(kind="tool", reason="look it up", tool="search.fetch_page", arguments={"url": "https://example.org/"},
               summary=None, required_tools=None, required_counts=None, category=None),
        Intent(kind="done", reason="done", tool=None, arguments=None, summary="Lighthouses guide ships.",
               required_tools=None, required_counts=None, category=None),
    ]}
    runner = JobRunner(conn, storage, fake_llm, fake_media, hub=client)
    job = runner.create(thread.id, project.id, goal)
    runner.start(job.id)
    import asyncio
    for _ in range(200):
        if jobs.get(conn, job.id).status in ("done", "failed"):
            break
        await asyncio.sleep(0.01)
    assert jobs.get(conn, job.id).status == "done", jobs.get(conn, job.id).error
    assert "search.fetch_page" in fake_llm.step_calls[0]["tools"]
    step = jobs.list_steps(conn, job.id)[0]
    assert step.tool == "search.fetch_page" and step.status == "done"
    assert json.loads(step.result_json)["data"]["title"] == "Lighthouses"


async def test_the_job_card_asks_and_passes_the_answer_on(app, client, conn, project):
    """A step waiting for the person's yes shows the question in its job card; the answer goes to the gateway, and
    only for a question this job is really waiting for."""
    from assistant import jobs, threads
    from assistant.web import routes
    thread = threads.create(conn, project.id, "t")
    job = app.state.job_runner.create(thread.id, project.id, "Send the summary to Anna")
    jobs.set_status(conn, job.id, "running")
    hub.PENDING["c" * 24] = {"tool": "send_mail", "arguments": {"to": "anna@example.org"}, "job_id": job.id}

    class FakeHub:
        decided = []

        async def decide(self, cid, allow):
            self.decided.append((cid, allow))
            hub.PENDING.pop(cid, None)
            return {"state": "done" if allow else "declined"}
    app.state.hub = FakeHub()
    try:
        html = routes._job_card_context(conn, app.state.storage, jobs.get(conn, job.id))["tool_questions"]
        assert html[0]["tool"] == "send_mail" and "anna@example.org" in html[0]["arguments_text"]
        r = await client.post(f"/jobs/{job.id}/tool-confirmations/{'x' * 24}", data={"allow": "1"})
        assert r.status_code == 404 and FakeHub.decided == []
        r = await client.post(f"/jobs/{job.id}/tool-confirmations/{'c' * 24}", data={"allow": "1"})
        assert r.status_code == 200, r.text
        assert FakeHub.decided == [("c" * 24, True)]
        assert "wants to run" not in r.text
    finally:
        hub.PENDING.clear()


async def test_cancelling_a_job_declines_its_open_questions(gateway):
    # Found live 2026-12-11: a cancelled job left its question open in ai-serve -- a later yes in the dashboard would
    # still have run the tool. decline_for_job says no to each of the job's questions.
    import asyncio
    g, client = gateway
    g.confirmation_states = ["pending"] * 10_000
    await client.refresh()
    ctx = Ctx()
    ctx.job_id = "job-1"
    waiting = asyncio.create_task(registry.get("mail.send_mail").function(ctx, to="a@example.org"))
    while not hub.pending_for_job("job-1"):
        await asyncio.sleep(0)
    await client.decline_for_job("job-1")
    with pytest.raises(hub.HubToolError, match="declined"):
        await waiting
    assert g.decisions == [("c" * 24, False)] and hub.PENDING == {}
    await client.decline_for_job("job-1")                    # nothing left: nothing asked
    assert len(g.decisions) == 1



async def test_a_downloaded_file_lands_in_the_project_with_its_source(gateway, storage, project, conn, fake_media):
    from assistant.tools.registry import Context
    g, client = gateway
    await client.refresh()
    ctx = Context(storage=storage, project_id=project.id, media=fake_media, conn=conn, embed_model="e")
    result = await registry.get("web.fetch_file").function(ctx, url="https://images.example.org/photo-1500?w=1200")
    assert g.file_requests == 1 and len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.name.startswith("photo-1500") and stored.name.endswith(".jpg") and stored.mime == "image/jpeg"
    assert storage.read_content(stored.id) == JPEG
    assert "https://images.example.org/photo-1500?w=1200" in result.summary and stored.name in result.summary
    # found live 2026-12-11: the model took the plugin's download id for a project file id -- it sees only the
    # project file's id now
    assert result.data["file_id"] == stored.id and "file" not in result.data and "F" * 32 not in str(result.data)
    assert stored.id in result.summary and "F" * 32 not in result.summary


async def test_a_file_that_isnt_a_picture_or_pdf_is_not_kept(gateway, storage, project, conn, fake_media):
    from assistant.tools.registry import Context
    g, client = gateway
    await client.refresh()
    ctx = Context(storage=storage, project_id=project.id, media=fake_media, conn=conn, embed_model="e")
    with pytest.raises(hub.HubToolError):
        await registry.get("web.fetch_file").function(ctx, url="https://example.org/other")


async def test_a_message_sees_the_hub_tools_before_the_first_decision(gateway, conn, storage, project, fake_llm,
                                                                      fake_media):
    """Found live 2026-12-11: tools switched on a minute earlier were missing from the reply and the first decision
    (only a running job refreshed the hub), so the model never chose them."""
    from httpx import ASGITransport, AsyncClient
    from assistant import threads
    from assistant.web.app import create_app
    g, client = gateway
    app = create_app(conn, storage, fake_llm, fake_media, auth_mode="test_without_login", hub=client)
    thread = threads.create(conn, project.id, "t")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        await c.post(f"/threads/{thread.id}/messages", data={"content": "Hallo"})
    assert "search.fetch_page" in [t.name for t in fake_llm.tool_calls[0]]


async def test_an_office_document_lands_in_the_project_too(gateway, storage, project, conn, fake_media):
    """Owner 2026-12-11: office documents too, also pptx (ai-serve checks their first bytes)."""
    from assistant.tools.registry import Context
    g, client = gateway
    await client.refresh()
    ctx = Context(storage=storage, project_id=project.id, media=fake_media, conn=conn, embed_model="e")
    result = await registry.get("web.fetch_file").function(ctx, url="https://example.org/slides")
    [stored] = result.artifacts
    assert stored.name.endswith(".pptx") and storage.read_content(stored.id) == b"PK\x03\x04slides"
