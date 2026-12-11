import json
import re

from assistant import jobs as jobs_module
from assistant import settings as settings_module
from assistant import threads as threads_module
from assistant.llm import Intent
from assistant.tools import registry as registry_module

# Filler tools for the plan-size gate tests: the gate only pauses when MORE than PLAN_THRESHOLD (5) tools are
# promised -- but the "done" promise check requires every promised name to REALLY run, so they have to be real,
# callable tools.
_FILLER_TOOLS = [f"test.web_filler{i}" for i in range(5)]
for _name in _FILLER_TOOLS:
    @registry_module.tool(
        name=_name, description="Test tool (filler for plan-size tests)",
        schema={"type": "object", "properties": {}}, role="reader", writes=False,
        label=_name, history=f"{_name} running …",
    )
    def _filler_function(ctx, **kwargs):
        return registry_module.Result(summary="ok")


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


def _url(fragment_html: str, attribute: str) -> str:
    match = re.search(rf'{attribute}="([^"]+)"', fragment_html)
    assert match, f"no {attribute} found in: {fragment_html!r}"
    return match.group(1)


def _bar_script(reason: str = "I'll make a bar chart.") -> list[Intent]:
    return [
        Intent(
            kind="tool", reason=reason, tool="chart.bar",
            arguments={"title": "Revenue", "categories": ["Jan", "Feb"], "values": [10, 20]},
        ),
        Intent(kind="done", summary="Chart created."),
    ]


def _bar_script_with_big_plan(
    reason: str = "I'll make a bar chart.",
) -> list[Intent]:
    # Single writing steps no longer pause -- only a promise of MORE than 5 tools does. For tests that check exactly
    # this gate, the promise has to consist of names that are really called (see _FILLER_TOOLS above).
    plan = ["chart.bar", *_FILLER_TOOLS]
    return [
        Intent(
            kind="tool", reason=reason, tool="chart.bar",
            arguments={"title": "Revenue", "categories": ["Jan", "Feb"], "values": [10, 20]},
            required_tools=plan,
        ),
        *[Intent(kind="tool", tool=n, arguments={}) for n in _FILLER_TOOLS],
        Intent(kind="done", summary="Chart created."),
    ]


def _all_jobs_for_thread(conn, thread_id):
    rows = conn.execute("SELECT id FROM jobs WHERE thread_id = ?", (thread_id,)).fetchall()
    return [jobs_module.get(conn, row["id"]) for row in rows]


async def test_message_with_big_plan_shows_job_card_without_running(
    client, conn, project, fake_llm
):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script_with_big_plan()

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})

    assert r.status_code == 200
    assert "Go ahead" in r.text
    assert "Make a bar chart" in r.text
    assert "chart.bar" in r.text  # the plan is shown, not the reason

    [job] = _all_jobs_for_thread(conn, t.id)
    assert job.status == "awaiting_confirmation"
    assert jobs_module.list_artifacts(conn, job.id) == []


async def test_message_with_single_writing_tool_runs_at_once(
    client, conn, project, fake_llm
):
    # Without a big plan a single writing step no longer pauses -- it runs through via SSE at once like a reading
    # step.
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script()

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})

    assert r.status_code == 200
    assert "Go ahead" not in r.text
    assert 'hx-ext="sse"' in r.text

    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]
    closing = [e for e, _ in events if e == "done"]

    assert closing == ["done"]
    assert "/files/" in updates[-1]
    assert "<img" in updates[-1]

    [job] = _all_jobs_for_thread(conn, t.id)
    done = jobs_module.get(conn, job.id)
    assert done.status == "done"
    [artifact] = jobs_module.list_artifacts(conn, job.id)

    image = await client.get(f"/files/{artifact.file_id}/content")
    assert image.status_code == 200
    assert image.content.startswith(b"\x89PNG")
    assert image.headers["content-type"] == "image/png"


async def test_classify_gets_effective_system_prompt_from_thread(client, conn, project, fake_llm):
    settings_module.update(conn, system_prompt="General.")
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Specific.")
    fake_llm.intents["Make a bar chart"] = _bar_script()

    await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})

    assert fake_llm.step_calls[0]["system_prompt_extra"] == "Specific."


async def test_classify_gets_thread_context_from_earlier_jobs(
    client, conn, project, storage, fake_llm
):
    # Found live: CLASSIFY used to decide with an empty history, even for a follow-up message in a running chat -- a
    # follow-up question about images created earlier thus had no chance to be recognised as kind="tool" with a real
    # file_id.
    t = threads_module.create(conn, project.id, title="Test")
    earlier_job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    file = storage.new_file(
        project.id, path="", name="image.png", content=b"png-data", origin="generated"
    )
    jobs_module.add_artifact(
        conn, earlier_job.id, file_id=file.id, kind="image.generate", title=file.name
    )

    fake_llm.intents["Describe the image"] = [Intent(kind="tool", tool="image.analyze", arguments={})]

    await client.post(f"/threads/{t.id}/messages", data={"content": "Describe the image"})

    # the fast reply already knows the files (so it can tell that a tool is needed) ...
    assert f"file_id={file.id}" in fake_llm.notes[0]
    # ... and the decision step that follows gets the whole context
    context = fake_llm.step_calls[0]["thread_context"]
    assert context is not None
    assert f"file_id={file.id}" in context


async def test_message_without_tool_falls_back_to_chat(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    # no script for this question -- FakeLLM returns the kind="conversation" default.

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "How are you?"})

    assert r.status_code == 200
    assert f"/threads/{t.id}/reply/" in r.text
    assert "Go ahead" not in r.text
    assert _all_jobs_for_thread(conn, t.id) == []


async def test_message_with_immediate_done_shows_answer_directly(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["2+2?"] = [Intent(kind="done", summary="4")]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "2+2?"})

    assert r.status_code == 200
    assert "4" in r.text
    assert "Go ahead" not in r.text
    assert 'hx-ext="sse"' not in r.text
    assert _all_jobs_for_thread(conn, t.id) == []

    messages = threads_module.list_messages(conn, t.id)
    assert [(m.role, m.content) for m in messages] == [("user", "2+2?"), ("assistant", "4")]


async def test_message_with_question_shows_question_via_sse_and_ends_job(
    client, conn, project, fake_llm
):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a chart"] = [
        Intent(
            kind="tool", tool="question.ask",
            arguments={"question": "Which numbers should I use?"},
        ),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a chart"})

    assert r.status_code == 200
    assert "Go ahead" not in r.text
    assert 'hx-ext="sse"' in r.text

    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]
    closing = [e for e, _ in events if e == "done"]

    assert closing == ["done"]
    assert "Which numbers should I use?" in updates[-1]

    [job] = _all_jobs_for_thread(conn, t.id)
    assert job.status == "done"
    messages = threads_module.list_messages(conn, t.id)
    assert [(m.role, m.content) for m in messages] == [
        ("user", "Make a chart"),
        ("assistant", "Which numbers should I use?"),
    ]


async def test_jobs_confirm_unknown_job_gives_404(client):
    r = await client.post("/jobs/does-not-exist/confirm")
    assert r.status_code == 404


async def test_jobs_confirm_twice_gives_conflict(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script_with_big_plan()
    await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})
    [job] = _all_jobs_for_thread(conn, t.id)

    first = await client.post(f"/jobs/{job.id}/confirm")
    second = await client.post(f"/jobs/{job.id}/confirm")

    assert first.status_code == 200
    assert second.status_code == 409


async def test_stagnation_pause_shows_note_and_resume_form(client, conn, project, fake_llm):
    # Found live: a model repeated the same refused call 17 times in a row. Instead of burning the safety limit, the
    # job now pauses and shows the person a note of its own + a point to step in -- unlike the plan-size pause, which
    # shows "Go ahead" instead.
    settings_module.update(conn, repeat_threshold=2)
    t = threads_module.create(conn, project.id, title="Test")
    goal = "Call the filler tool repeatedly"
    fake_llm.intents[goal] = [
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),  # duplicate, count 1
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),  # duplicate, count 2 -> pause
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": goal})
    events = await _sse_events(client, _url(r.text, "sse-connect"))

    last_update = [d for e, d in events if e == "update"][-1]
    assert "resume" in last_update
    assert "Go ahead" not in last_update  # not the plan-size pause

    [job] = _all_jobs_for_thread(conn, t.id)
    paused = jobs_module.get(conn, job.id)
    assert paused.status == "awaiting_confirmation"
    assert paused.confirmed_at is None


async def test_jobs_resume_unknown_job_gives_404(client):
    r = await client.post("/jobs/does-not-exist/resume")
    assert r.status_code == 404


async def test_jobs_resume_when_not_paused_gives_conflict(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script()
    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})
    await _sse_events(client, _url(r.text, "sse-connect"))
    [job] = _all_jobs_for_thread(conn, t.id)

    r = await client.post(f"/jobs/{job.id}/resume")

    assert r.status_code == 409


async def test_jobs_resume_after_stagnation_continues_job(client, conn, project, fake_llm):
    settings_module.update(conn, repeat_threshold=2)
    t = threads_module.create(conn, project.id, title="Test")
    goal = "Call the filler tool repeatedly"
    fake_llm.intents[goal] = [
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),
        Intent(kind="tool", tool=_FILLER_TOOLS[0], arguments={}),
        Intent(kind="done", summary="Done!"),
    ]
    r = await client.post(f"/threads/{t.id}/messages", data={"content": goal})
    await _sse_events(client, _url(r.text, "sse-connect"))
    [job] = _all_jobs_for_thread(conn, t.id)

    r = await client.post(f"/jobs/{job.id}/resume", data={"hint": "Use something else"})

    assert r.status_code == 200
    resumed = jobs_module.get(conn, job.id)
    assert resumed.status == "running"  # resume() sets the status synchronously
    assert resumed.confirmed_at is None  # no plan approval as with confirm()


async def test_file_content_returns_bytes_and_mimetype(client, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.png", content=b"\x89PNGxyz", origin="generated", mime="image/png"
    )

    r = await client.get(f"/files/{file.id}/content")

    assert r.status_code == 200
    assert r.content == b"\x89PNGxyz"
    assert r.headers["content-type"] == "image/png"


async def test_file_content_unknown_id_gives_404(client):
    r = await client.get("/files/does-not-exist/content")
    assert r.status_code == 404


async def test_mermaid_artifact_is_rendered_inline(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a flowchart"] = [
        Intent(
            kind="tool", reason="I'll make a flowchart.", tool="chart.mermaid",
            arguments={"title": "Process", "code": "flowchart TD\n  A --> B"},
        ),
        Intent(kind="done", summary="Flowchart created."),
    ]
    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a flowchart"})

    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]

    assert 'class="mermaid"' in updates[-1]
    assert "flowchart TD" in updates[-1]
    # Jinja2 escapes "-->" to "--&gt;" -- rightly so (the code can come from the LLM, the browser decodes HTML
    # entities again when rendering .mermaid text content).
    assert "A --&gt; B" in updates[-1]


async def test_thread_page_shows_finished_job_after_reload(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script()
    await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})
    [job] = _all_jobs_for_thread(conn, t.id)
    await client.post(f"/jobs/{job.id}/confirm")
    await _sse_events(client, f"/jobs/{job.id}/events")  # let it run until finished

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200
    assert "<img" in r.text
    assert "/content" in r.text
    assert "Make a bar chart" in r.text


async def test_thread_page_shows_unconfirmed_job_with_go_ahead_button(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script_with_big_plan()
    await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})

    r = await client.get(f"/threads/{t.id}")

    assert "Go ahead" in r.text


async def test_thread_page_shows_messages_and_jobs_in_order(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = _bar_script()
    await client.post(f"/threads/{t.id}/messages", data={"content": "Hello first"})
    await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"})

    r = await client.get(f"/threads/{t.id}")

    pos_first = r.text.index("Hello first")
    pos_second = r.text.index("Make a bar chart")
    assert pos_first < pos_second


def _search_script(question: str = "Runestones") -> list[Intent]:
    return [
        Intent(
            kind="tool", reason="I'm searching your documents.", tool="knowledge.search",
            arguments={"question": question},
        ),
        Intent(kind="done", summary="Search finished."),
    ]


async def test_message_with_only_reading_steps_runs_at_once(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Search for runestones"] = _search_script()

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Search for runestones"})

    assert r.status_code == 200
    assert "Go ahead" not in r.text
    assert 'hx-ext="sse"' in r.text
    [job] = _all_jobs_for_thread(conn, t.id)
    assert job.status in ("running", "done")


async def test_search_hits_are_shown_in_job_card(client, conn, storage, project, fake_llm, fake_media):
    from assistant.knowledge import index as index_module

    t = threads_module.create(conn, project.id, title="Test")
    file = storage.new_file(
        project.id, path="", name="book.txt", content=b"x", origin="upload", mime="text/plain"
    )
    vector = [1.0] + [0.0] * 1023
    index_module.save_chunk(
        conn, file.id, ordinal=0, text="A runestone is an inscribed memorial stone.",
        location={"page": 7}, embedding=vector, embedding_model="bge-m3-Q8_0.gguf",
    )
    fake_media.embed_answer = vector
    fake_llm.intents["Search for runestones"] = _search_script()

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Search for runestones"})
    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]

    assert "runestone" in updates[-1]
    assert "book.txt" in updates[-1]
    assert "Page 7" in updates[-1]


async def test_image_analyze_answer_is_shown_in_job_card(
    client, conn, storage, project, fake_llm, fake_media
):
    t = threads_module.create(conn, project.id, title="Test")
    image = storage.new_file(
        project.id, path="", name="chart.png", content=b"x", origin="upload", mime="image/png"
    )
    fake_media.description_answer = "The values are 12, 25 and 40."
    fake_llm.intents["Analyze the chart"] = [
        Intent(
            kind="tool", reason="I'm analyzing the image.", tool="image.analyze",
            arguments={"file_id": image.id, "question": "Values?"},
        ),
        Intent(kind="done", summary="Analysis finished."),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Analyze the chart"})
    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]

    assert "The values are 12, 25 and 40." in updates[-1]


async def test_table_compute_result_is_shown_in_job_card(client, conn, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Compute the decades"] = [
        Intent(
            kind="tool", reason="I'm computing the means per decade.", tool="table.compute",
            arguments={
                "data": [{"year": 1991, "value": 10}, {"year": 1995, "value": 20}],
                "group_by": "decade",
                "operations": ["mean"],
            },
        ),
        Intent(kind="done", summary="Computation finished."),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Compute the decades"})
    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]

    assert "1990s" in updates[-1]
    assert "15" in updates[-1]


async def test_table_compare_with_pairs_result_is_shown_in_job_card(
    client, conn, project, fake_llm,
):
    # Found live: _job_card_context() used to assume Result.data is ALWAYS a dict (data.get(...), "question" in
    # data, ...) -- but table.compare's pairs mode returns data as a LIST. That crashed EVERY route rendering a job
    # card for such a step (start, SSE update, resume, thread history) with a raw 500
    # (AttributeError: 'list' object has no attribute 'get').
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Compare the seasons"] = [
        Intent(
            kind="tool", reason="I'm comparing all seasons at once.",
            tool="table.compare",
            arguments={
                "pairs": [
                    {"base": 2.5, "comparison": 3.8, "base_label": "Winter 1925", "comparison_label": "Winter 2025"},
                ],
            },
        ),
        Intent(kind="done", summary="Comparison finished."),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Compare the seasons"})

    assert r.status_code == 200
    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]
    assert "Winter" in updates[-1]


def _csv_update_script(file_id: str, value: int = 99) -> list[Intent]:
    return [
        Intent(
            kind="tool", reason="I'm updating the table.", tool="table.create_csv",
            arguments={
                "title": "Report", "data": [{"year": 2024, "value": value}],
                "update_file_id": file_id,
            },
        ),
        Intent(kind="done", summary="Updated."),
    ]


async def test_update_runs_at_once_and_shows_diff_afterwards(
    client, conn, storage, project, fake_llm
):
    # An update no longer pauses -- it runs at once, the diff appears as a result, not as a confirmation beforehand.
    t = threads_module.create(conn, project.id, title="Test")
    file = storage.new_file(
        project.id, path="", name="report.csv", content=b"year,value\r\n2024,1\r\n",
        origin="generated", mime="text/csv",
    )
    fake_llm.intents["Update the report"] = _csv_update_script(file.id, value=99)

    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Update the report"})

    assert r.status_code == 200
    assert "Go ahead" not in r.text
    assert 'hx-ext="sse"' in r.text

    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]
    closing = [e for e, _ in events if e == "done"]

    assert closing == ["done"]
    assert "Apply change" not in updates[-1]  # no confirmation form any more
    assert "99" in updates[-1]
    assert "report.csv" in updates[-1]

    done = jobs_module.get(conn, _all_jobs_for_thread(conn, t.id)[0].id)
    assert done.status == "done"
    updated_file = storage.get_file(file.id)
    assert updated_file.current_version == 2
    assert b"99" in storage.read_content(file.id)


async def test_image_update_shows_old_and_new_image_side_by_side(
    client, conn, storage, project, fake_llm
):
    # Mime-aware diff display: a chart is not text -- the diff therefore shows both PNG versions side by side instead
    # of a unified diff.
    t = threads_module.create(conn, project.id, title="Test")
    goal = "Update the chart"
    fake_llm.intents[goal] = [
        Intent(
            kind="tool", tool="chart.bar",
            arguments={"title": "X", "categories": ["A"], "values": [1]},
        ),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": goal})
    await _sse_events(client, _url(r.text, "sse-connect"))
    [job] = _all_jobs_for_thread(conn, t.id)
    [artifact] = jobs_module.list_artifacts(conn, job.id)

    fake_llm.intents["Update it again"] = [
        Intent(
            kind="tool", tool="chart.bar",
            arguments={
                "title": "X", "categories": ["A", "B"], "values": [1, 2],
                "update_file_id": artifact.file_id,
            },
        ),
        Intent(kind="done", summary="Done!"),
    ]
    r2 = await client.post(f"/threads/{t.id}/messages", data={"content": "Update it again"})
    events = await _sse_events(client, _url(r2.text, "sse-connect"))

    last_update = [d for e, d in events if e == "update"][-1]
    assert f"/files/{artifact.file_id}/content/1" in last_update
    assert f"/files/{artifact.file_id}/content/2" in last_update
    assert "<img" in last_update


async def test_binary_update_shows_version_note_and_download(
    client, conn, storage, project, fake_llm
):
    # PDF/audio/video are neither text nor image -- a plain note with a download link to the previous version
    # instead of a preview diff.
    t = threads_module.create(conn, project.id, title="Test")
    goal = "Create a PDF"
    fake_llm.intents[goal] = [
        Intent(
            kind="tool", tool="document.create_pdf",
            arguments={"title": "Report", "pages": [{"text": "Page one"}]},
        ),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": goal})
    await _sse_events(client, _url(r.text, "sse-connect"))
    [job] = _all_jobs_for_thread(conn, t.id)
    [artifact] = jobs_module.list_artifacts(conn, job.id)

    fake_llm.intents["Update the PDF"] = [
        Intent(
            kind="tool", tool="document.create_pdf",
            arguments={
                "title": "Report", "pages": [{"text": "Page one"}, {"text": "Page two"}],
                "update_file_id": artifact.file_id,
            },
        ),
        Intent(kind="done", summary="Done!"),
    ]
    r2 = await client.post(f"/threads/{t.id}/messages", data={"content": "Update the PDF"})
    events = await _sse_events(client, _url(r2.text, "sse-connect"))

    last_update = [d for e, d in events if e == "update"][-1]
    assert f"/files/{artifact.file_id}/content/1" in last_update
    assert "<img" not in last_update


async def test_check_is_shown_in_job_card(client, conn, storage, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    goal = "Create a CSV"
    fake_llm.intents[goal] = [
        Intent(
            kind="tool", tool="table.create_csv",
            arguments={"title": "Report", "data": [{"year": 2024, "value": 1}]},
        ),
        Intent(kind="done", summary="Done!"),
    ]

    r = await client.post(f"/threads/{t.id}/messages", data={"content": goal})
    events = await _sse_events(client, _url(r.text, "sse-connect"))
    updates = [d for e, d in events if e == "update"]

    assert "Check" in updates[-1]
    assert "table.check_csv_well_formed" in updates[-1]
    assert "OK" in updates[-1]


async def test_update_diff_with_unknown_file_id_does_not_crash(client, conn, project):
    # A crash guard for the diff afterwards: an "update" entry inserted by hand (or by a future bug) with a file_id
    # that no longer exists must not bring the page down with a 500.
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    step = jobs_module.create_step(
        conn, job.id, ordinal=0, tool="table.create_csv", arguments_json="{}",
    )
    jobs_module.set_step_status(
        conn, step.id, "done",
        result_json=json.dumps({
            "summary": "x", "data": None, "artifacts": [],
            "update": {"file_id": "does-not-exist", "previous_version": 1},
        }),
    )

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200


async def test_roll_back_restores_previous_version(client, conn, storage, project, fake_llm):
    t = threads_module.create(conn, project.id, title="Test")
    file = storage.new_file(
        project.id, path="", name="report.csv", content=b"year,value\r\n2024,1\r\n",
        origin="generated", mime="text/csv",
    )
    storage.update(file.id, content=b"broken")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.set_status(conn, job.id, "done")
    jobs_module.add_artifact(conn, job.id, file_id=file.id, kind="table.create_csv", title=file.name)

    r = await client.post(f"/jobs/{job.id}/files/{file.id}/roll-back")

    assert r.status_code == 200
    assert storage.get_file(file.id).current_version == 3
    assert storage.read_content(file.id) == b"year,value\r\n2024,1\r\n"


async def test_roll_back_unknown_file_gives_404(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    r = await client.post(f"/jobs/{job.id}/files/does-not-exist/roll-back")

    assert r.status_code == 404


async def test_roll_back_without_previous_version_gives_409(client, conn, storage, project):
    t = threads_module.create(conn, project.id, title="Test")
    file = storage.new_file(
        project.id, path="", name="new.csv", content=b"year,value\n2024,1\n", origin="generated"
    )
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    r = await client.post(f"/jobs/{job.id}/files/{file.id}/roll-back")

    assert r.status_code == 409


async def test_roll_back_unknown_job_gives_404(client, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"1", origin="generated"
    )
    r = await client.post(f"/jobs/does-not-exist/files/{file.id}/roll-back")
    assert r.status_code == 404


# --- UX: compact step list (only the last 3 + the running step visible, the rest behind <details>), retry mark after
# an error, rough remainder ---

def _add_step(conn, job_id, ordinal, tool, status="done", error=None):
    s = jobs_module.create_step(conn, job_id, ordinal=ordinal, tool=tool, arguments_json="{}")
    if status != "waiting":
        s = jobs_module.set_step_status(conn, s.id, status=status, error=error)
    return s


async def test_running_job_shows_only_compact_step_list_with_details_toggle(
    client, conn, project
):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    for i, name in enumerate(["test.stage1", "test.stage2", "test.stage3", "test.stage4", "test.stage5"]):
        _add_step(conn, job.id, i, name)

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200
    compact_part = r.text.split("<details", 1)[0]
    # Only the last 3 stand outside the <details> toggle ...
    assert "test.stage3" in compact_part
    assert "test.stage4" in compact_part
    assert "test.stage5" in compact_part
    assert "test.stage1" not in compact_part
    assert "test.stage2" not in compact_part
    # ... the full list stays reachable through the toggle.
    assert "Show all 5 steps" in r.text
    assert "test.stage1" in r.text
    assert "test.stage2" in r.text


async def test_running_job_shows_running_step_in_addition_to_compact_list(
    client, conn, project
):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    for i, name in enumerate(["test.stage1", "test.stage2", "test.stage3", "test.stage4"]):
        _add_step(conn, job.id, i, name)
    _add_step(conn, job.id, 4, "test.running_now", status="running")

    r = await client.get(f"/threads/{t.id}")

    compact_part = r.text.split("<details", 1)[0]
    assert "test.running_now" in compact_part


async def test_running_job_with_few_steps_shows_no_details_toggle(
    client, conn, project
):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    _add_step(conn, job.id, 0, "test.single_step")

    r = await client.get(f"/threads/{t.id}")

    assert "steps-details" not in r.text


async def test_running_job_marks_real_retry_after_error(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    _add_step(conn, job.id, 0, "image.generate", status="done")
    _add_step(conn, job.id, 1, "image.generate", status="failed", error="500 from the gateway")
    _add_step(conn, job.id, 2, "image.generate", status="done")

    r = await client.get(f"/threads/{t.id}")

    assert r.text.count("🔁") == 1


async def test_running_job_does_not_mark_system_repetition_as_retry(client, conn, project):
    # duplicate_refused/done_refused/decision_failed are the error markers themselves (see job_runner.py) -- the 🔁
    # mark belongs only to the real tool step after them, not to each single system marker in a stagnation chain.
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    _add_step(conn, job.id, 0, "image.generate", status="failed")
    _add_step(conn, job.id, 1, "system.duplicate_refused", status="failed")
    _add_step(conn, job.id, 2, "system.duplicate_refused", status="failed")
    _add_step(conn, job.id, 3, "image.generate", status="done")

    r = await client.get(f"/threads/{t.id}")

    # The compact view (before the <details> toggle) shows the mark exactly once -- that it appears a second time in
    # the expanded full text (the same step) is intended, not a miscount.
    compact_part = r.text.split("<details", 1)[0]
    assert compact_part.count("🔁") == 1
    assert "Repetition detected and refused" in r.text
    assert "system.duplicate_refused" not in r.text  # a readable label instead of the raw name


async def test_running_job_shows_rough_remainder_of_promised_tools(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.add_required_tools(conn, job.id, ["a.one", "a.two", "a.three"])
    _add_step(conn, job.id, 0, "a.one", status="done")

    r = await client.get(f"/threads/{t.id}")

    assert "Still pending" in r.text
    pending_line = next(line for line in r.text.splitlines() if "Still pending" in line)
    assert "a.two" in pending_line
    assert "a.three" in pending_line
    assert "a.one" not in pending_line


async def test_finished_job_shows_steps_behind_details_toggle(client, conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    _add_step(conn, job.id, 0, "test.step")
    jobs_module.set_status(conn, job.id, "done")

    r = await client.get(f"/threads/{t.id}")

    assert "✓ Done" in r.text
    compact_part = r.text.split("<details", 1)[0]
    assert "test.step" not in compact_part
    assert "test.step" in r.text


async def test_artifact_image_is_rendered_as_thumbnail_with_preview_link(
    client, conn, storage, project
):
    t = threads_module.create(conn, project.id, title="Test")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    file = storage.new_file(
        project.id, path="", name="image.png", content=b"\x89PNGxyz", origin="generated", mime="image/png"
    )
    jobs_module.add_artifact(conn, job.id, file_id=file.id, kind="image.generate", title=file.name)
    jobs_module.set_status(conn, job.id, "done")

    r = await client.get(f"/threads/{t.id}")

    assert r.status_code == 200
    assert 'class="artifact-thumb"' in r.text
    assert f'data-file-id="{file.id}"' in r.text
    assert 'data-file-mime="image/png"' in r.text
    assert f'data-project-id="{project.id}"' in r.text
    assert f'Download {file.name}' in r.text  # the download link stays in addition
