"""The fast path (assistant/web/runs.py, routes.message_send): a conversation answers at once; only an answer that
begins with JOB_MARKER runs the slow decision step. Measured 2026-12-11: first words after ~0.75 s instead of ~5 s.
A reply being written can be stopped -- by its button or by the person sending the next message."""
import asyncio
import re

from assistant import threads as threads_module
from assistant.llm import JOB_MARKER, Intent, marker_state


def test_marker_state():
    assert marker_state("") == "open"
    assert marker_state("  [[J") == "open"
    assert marker_state("[[JOB]]") == "job"
    assert marker_state("\n[[JOB]]\n<|tool_call>...") == "job"
    assert marker_state("Hallo!") == "reply"
    assert marker_state("[[Hinweis]]") == "reply"


def _run_url(html):
    return re.search(r'sse-connect="([^"]+)"', html).group(1)


async def test_a_conversation_never_runs_the_decision_step(client, conn, project, fake_llm):
    fake_llm.default = "Mir geht es gut."
    t = threads_module.create(conn, project.id, title="Test")

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Wie geht es dir?"})

    assert f"/threads/{t.id}/reply/" in r.text
    assert fake_llm.step_calls == []


async def test_a_marked_answer_becomes_a_job_and_its_stream_is_closed(client, conn, project, fake_llm):
    closed = []

    async def reply(messages, system_prompt_extra=None, tools=None, offer_job=False, note=None):
        try:
            yield "[[JO"
            yield "B]]"
            yield "<|tool_call>call:chart.bar{...}"   # Gemma went on like this in the measurement
        finally:
            closed.append(True)

    fake_llm.reply = reply
    fake_llm.intents["Mach ein Diagramm"] = [Intent(kind="done", summary="Fertig.")]
    t = threads_module.create(conn, project.id, title="Test")

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Mach ein Diagramm"})

    assert len(fake_llm.step_calls) == 1
    assert closed == [True]
    assert "Fertig." in r.text and "tool_call" not in r.text
    assert JOB_MARKER not in "".join(m.content for m in threads_module.list_messages(conn, t.id))


def _slow_reply(release: asyncio.Event):
    async def reply(messages, system_prompt_extra=None, tools=None, offer_job=False, note=None):
        yield "Es war einmal "
        await release.wait()
        yield "ein Ende."
    return reply


async def test_the_stop_button_keeps_the_text_so_far(client, conn, project, fake_llm):
    fake_llm.reply = _slow_reply(asyncio.Event())
    t = threads_module.create(conn, project.id, title="Test")
    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Erzähl was"})
    assert "/stop" in r.text
    run_id = re.search(r"/reply/([0-9a-f]+)/stop", r.text).group(1)

    stop = await client.post(f"/threads/{t.id}/reply/{run_id}/stop")

    assert stop.status_code == 204
    roles = [(m.role, m.content) for m in threads_module.list_messages(conn, t.id)]
    assert roles[-1] == ("assistant", "Es war einmal  …")


async def test_writing_again_stops_the_reply_being_written(client, conn, project, fake_llm):
    fake_llm.reply = _slow_reply(asyncio.Event())
    t = threads_module.create(conn, project.id, title="Test")
    await client.post(f"/threads/{t.id}/messages", data={"content": "Erzähl was"})

    fake_llm.reply = type(fake_llm).reply.__get__(fake_llm)   # the next answer comes at once
    await client.post(f"/threads/{t.id}/messages", data={"content": "Halt, lieber was anderes"})

    contents = [m.content for m in threads_module.list_messages(conn, t.id)]
    assert contents[:3] == ["Erzähl was", "Es war einmal  …", "Halt, lieber was anderes"]


async def test_stopping_a_reply_of_another_conversation_is_refused(client, conn, project, fake_llm):
    fake_llm.reply = _slow_reply(asyncio.Event())
    t = threads_module.create(conn, project.id, title="A")
    other = threads_module.create(conn, project.id, title="B")
    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Erzähl was"})
    run_id = re.search(r"/reply/([0-9a-f]+)/stop", r.text).group(1)

    assert (await client.post(f"/threads/{other.id}/reply/{run_id}/stop")).status_code == 404
    assert (await client.post(f"/threads/{t.id}/reply/unknown/stop")).status_code == 404
    await client.post(f"/threads/{t.id}/reply/{run_id}/stop")
