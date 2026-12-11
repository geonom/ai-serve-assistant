import re

from assistant import settings as settings_module
from assistant import threads as threads_module


async def _sse_events(client, url):
    events = []
    async with client.stream("GET", url) as resp:
        assert resp.status_code == 200
        event = None
        data_lines = []
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: "):])
            elif line == "":
                if event is not None:
                    events.append((event, "\n".join(data_lines)))
                event, data_lines = None, []
    return events


def _run_url(fragment_html: str) -> str:
    match = re.search(r'sse-connect="([^"]+)"', fragment_html)
    assert match, f"no sse-connect found in: {fragment_html!r}"
    return match.group(1)


async def test_send_message_stores_user_message_at_once(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Hello Assistant"})

    assert r.status_code == 200
    stored = threads_module.list_messages(conn, t.id)
    # The reply starts during the request (fast path); the person's message is stored first.
    assert (stored[0].role, stored[0].content) == ("user", "Hello Assistant")


async def test_send_message_returns_fragment_with_user_text_and_sse_connection(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Hello Assistant"})

    assert "Hello Assistant" in r.text
    assert 'hx-ext="sse"' in r.text
    assert f"/threads/{t.id}/reply/" in r.text


async def test_send_message_unknown_thread_gives_404(client):
    r = await client.post("/threads/does-not-exist/messages", data={"content": "x"})

    assert r.status_code == 404


async def test_sse_stream_delivers_reply_and_closes(client, conn, project, fake_llm):
    fake_llm.default = "Hello, how can I help?"
    t = threads_module.create(conn, project.id, title="Test")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Hi"})
    events = await _sse_events(client, _run_url(start.text))

    updates = [d for e, d in events if e == "update"]
    closing = [e for e, _ in events if e == "done"]
    assert closing == ["done"]
    assert "Hello, how can I help?" in updates[-1]


async def test_reply_is_stored_after_stream_end(client, conn, project, fake_llm):
    fake_llm.default = "Sure, gladly."
    t = threads_module.create(conn, project.id, title="Test")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Hi"})
    await _sse_events(client, _run_url(start.text))

    stored = threads_module.list_messages(conn, t.id)
    assert [(m.role, m.content) for m in stored] == [
        ("user", "Hi"),
        ("assistant", "Sure, gladly."),
    ]


async def test_llm_gets_previous_history(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.add_message(conn, t.id, role="user", content="First question")
    threads_module.add_message(conn, t.id, role="assistant", content="First answer")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Second question"})
    await _sse_events(client, _run_url(start.text))

    [history] = fake_llm.calls
    assert [(m["role"], m["content"]) for m in history] == [
        ("user", "First question"),
        ("assistant", "First answer"),
        ("user", "Second question"),
    ]


async def test_llm_gets_tool_catalog_for_chat_identity(client, conn, project, fake_llm):
    # Found live: reply() without the tool catalog slipped into a foreign AI identity (ChatGPT/DALL-E) -- the real
    # catalog must arrive so that base_system_text() can build it in correctly.
    from assistant.tools import registry as registry_module

    t = threads_module.create(conn, project.id, title="Test")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Hi"})
    await _sse_events(client, _run_url(start.text))

    [tools] = fake_llm.tool_calls
    assert {w.name for w in tools} == {w.name for w in registry_module.all()}


async def test_llm_gets_effective_system_prompt_from_thread(client, conn, project, fake_llm):
    settings_module.update(conn, system_prompt="General.")
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Specific.")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Hi"})
    await _sse_events(client, _run_url(start.text))

    assert fake_llm.system_prompt_calls == ["Specific."]


async def test_llm_gets_general_system_prompt_without_override(client, conn, project, fake_llm):
    settings_module.update(conn, system_prompt="General.")
    t = threads_module.create(conn, project.id, title="Test")

    start = await client.post(f"/threads/{t.id}/messages", data={"content": "Hi"})
    await _sse_events(client, _run_url(start.text))

    assert fake_llm.system_prompt_calls == ["General."]


async def test_set_system_prompt_stores_override_and_shows_it(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    r = await client.post(
        f"/threads/{t.id}/system_prompt", data={"system_prompt": "Always answer in German."}
    )

    assert r.status_code == 200
    assert "Always answer in German." in r.text
    assert threads_module.get(conn, t.id).system_prompt == "Always answer in German."


async def test_set_system_prompt_with_empty_string_removes_override(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Set first.")

    r = await client.post(f"/threads/{t.id}/system_prompt", data={"system_prompt": ""})

    assert r.status_code == 200
    assert threads_module.get(conn, t.id).system_prompt is None


async def test_set_system_prompt_unknown_thread_gives_404(client):
    r = await client.post("/threads/does-not-exist/system_prompt", data={"system_prompt": "x"})

    assert r.status_code == 404
