import asyncio
import json

import pytest

from assistant import jobs as jobs_module
from assistant import settings as settings_module
from assistant import threads as threads_module
from assistant.job_runner import JobRunner, _consecutive_refusals, _thread_context_text
from assistant.llm import FakeLLM, Intent
from assistant.tools import registry


def _thread(conn, project):
    return threads_module.create(conn, project.id, title="Test")


async def _wait_until(conn, job_id, statuses, timeout=5.0):
    rounds = int(timeout / 0.01)
    for _ in range(rounds):
        job = jobs_module.get(conn, job_id)
        if job.status in statuses:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach one of the statuses {statuses} in time")


def _register(name, writes, calls, result_factory=None):
    @registry.tool(
        name=name,
        description="Test tool",
        schema={"type": "object", "properties": {}},
        role="editor" if writes else "reader",
        writes=writes,
        label=name,
        history=f"{name} running …",
    )
    def _function(ctx, **kwargs):
        calls.append(kwargs)
        if result_factory is not None:
            return result_factory(ctx, **kwargs)
        return registry.Result(summary=f"{name} done")

    return _function


def test_thread_context_text_without_history_returns_none(conn, project):
    t = _thread(conn, project)

    assert _thread_context_text(conn, t.id) is None


def test_thread_context_text_contains_previous_messages(conn, project):
    t = _thread(conn, project)
    threads_module.add_message(conn, t.id, role="user", content="First question")
    threads_module.add_message(conn, t.id, role="assistant", content="First answer")

    text = _thread_context_text(conn, t.id)

    assert "First question" in text
    assert "First answer" in text


def test_thread_context_text_contains_files_from_earlier_jobs(conn, project, storage):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    file = storage.new_file(project.id, path="", name="picture.png", content=b"png-data", origin="generated")
    jobs_module.add_artifact(conn, job.id, file_id=file.id, kind="image.generate", title=file.name)

    text = _thread_context_text(conn, t.id)

    assert f"file_id={file.id}" in text
    assert "name=picture.png" in text


def test_thread_context_text_leaves_out_current_job(conn, project, storage):
    # The running job has its OWN history (see _history_from_steps) -- its
    # files should not show up here twice, only files from OTHER, earlier jobs
    # of the same chat.
    t = _thread(conn, project)
    running_job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    file = storage.new_file(project.id, path="", name="picture.png", content=b"png-data", origin="generated")
    jobs_module.add_artifact(
        conn, running_job.id, file_id=file.id, kind="image.generate", title=file.name
    )

    text = _thread_context_text(conn, t.id, current_job_id=running_job.id)

    assert text is None


def test_thread_context_text_truncates_long_messages(conn, project):
    t = _thread(conn, project)
    threads_module.add_message(conn, t.id, role="user", content="x" * 1000)

    text = _thread_context_text(conn, t.id)

    assert len(text) < 1000


async def test_next_step_gets_effective_system_prompt_of_thread(
    conn, project, storage, fake_media
):
    calls = []
    _register("test.read", writes=False, calls=calls)
    goal = "Read something and let me know"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.read", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    threads_module.set_system_prompt(conn, t.id, "Always answer in German.")
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    assert all(
        c["system_prompt_extra"] == "Always answer in German." for c in llm.step_calls
    )


async def test_next_step_gets_none_without_system_prompt(conn, project, storage, fake_media):
    calls = []
    _register("test.read", writes=False, calls=calls)
    goal = "Read something and let me know"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.read", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    assert all(c["system_prompt_extra"] is None for c in llm.step_calls)


async def test_reading_steps_only_run_until_done_and_post_message(conn, project, storage, fake_media):
    calls = []
    _register("test.read", writes=False, calls=calls)
    goal = "Read something and let me know"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.read", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    assert job.status == "running"

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert len(calls) == 1
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done"]
    messages = threads_module.list_messages(conn, t.id)
    assert messages[-1].content == "Done!"


async def test_writing_step_without_big_plan_runs_through_at_once(conn, project, storage, fake_media):
    # Single file changes don't pause any more -- only a promise of MORE than
    # plan_threshold tools does (see below).
    calls = []
    _register("test.writes", writes=True, calls=calls)
    goal = "Make something"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.writes", arguments={"x": 1}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{"x": 1}]
    [step] = jobs_module.list_steps(conn, job.id)
    assert step.status == "done"


async def test_job_with_big_plan_pauses_and_shows_the_plan(conn, project, storage, fake_media):
    # The only remaining pause: the model itself promises MORE than
    # plan_threshold (5) tools -- whether the first proposed step writes or
    # reads.
    calls = []
    _register("test.writes", writes=True, calls=calls)
    goal = "Big job"
    plan = ["a", "b", "c", "d", "e", "f"]  # 6 tools -- above the threshold
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.writes", arguments={"x": 1},
            required_tools=plan,
        ),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "failed"})

    assert paused.status == "awaiting_confirmation"
    assert calls == []
    assert sorted(json.loads(paused.required_tools_json)) == sorted(plan)
    [step] = jobs_module.list_steps(conn, job.id)
    assert step.status == "proposed"
    assert step.tool == "test.writes"


def _register_several_reading(prefix: str, count: int, calls: list) -> list[str]:
    names = []
    for i in range(count):
        name = f"{prefix}{i}"
        _register(name, writes=False, calls=calls)
        names.append(name)
    return names


async def test_confirm_runs_step_and_carries_on(conn, project, storage, fake_media):
    calls = []
    _register("test.writes", writes=True, calls=calls)
    # 5 more tools that are actually called -- the promise must consist of
    # REALLY run names, otherwise the (independent, already existing) promise
    # check refuses "done".
    more = _register_several_reading("test.read", 5, calls)
    plan = ["test.writes", *more]
    goal = "Big job"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.writes", arguments={"x": 1},
            required_tools=plan,
        ),
        *[Intent(kind="tool", tool=n, arguments={}) for n in more],
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"awaiting_confirmation"})

    runner.confirm(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert finished.confirmed_at is not None
    assert calls[0] == {"x": 1}
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done"] * 6


async def test_second_writing_step_after_confirmation_does_not_pause_again(
    conn, project, storage, fake_media
):
    calls = []
    _register("test.writes2", writes=True, calls=calls)
    more = _register_several_reading("test.read2_", 5, calls)
    plan = ["test.writes2", *more]
    goal = "Make something twice"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.writes2", arguments={"n": 1},
            required_tools=plan,
        ),
        Intent(kind="tool", tool="test.writes2", arguments={"n": 2}),
        *[Intent(kind="tool", tool=n, arguments={}) for n in more],
        Intent(kind="done", summary="Both done"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"awaiting_confirmation"})

    runner.confirm(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls[0] == {"n": 1}
    assert calls[1] == {"n": 2}
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done"] * 7
    # no second gate -- the second test.writes2 call ran without another pause
    assert not any(s.status == "proposed" for s in steps[1:])


async def test_failing_step_ends_visibly_but_not_the_whole_job(
    conn, project, storage, fake_media
):
    # Found live: EVERY tool exception used to end the whole job at once --
    # the model never got to see the cause of the error and could never react
    # itself, unlike with the refusals (done/duplicate). Now the same
    # principle: a real, visible failed step instead of a silent total abort --
    # the job carries on, the model decides the next step with the error
    # message already in the history.
    @registry.tool(
        name="test.broken", description="always raises an error",
        schema={"type": "object", "properties": {}}, role="reader", writes=False,
        label="Broken", history="Failing …",
    )
    def broken(ctx):
        raise RuntimeError("broken on purpose")

    goal = "Do the broken thing"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.broken", arguments={}),
        Intent(kind="done", summary="Done anyway"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    [step] = jobs_module.list_steps(conn, job.id)
    assert step.status == "failed"
    assert "broken on purpose" in step.error


async def test_model_can_try_another_tool_after_tool_error(
    conn, project, storage, fake_media
):
    calls = []

    @registry.tool(
        name="test.broken2", description="always raises an error",
        schema={"type": "object", "properties": {}}, role="reader", writes=False,
        label="Broken", history="Failing …",
    )
    def broken(ctx):
        raise RuntimeError("wrong argument format")

    _register("test.works", writes=False, calls=calls)

    goal = "Try it another way if need be"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.broken2", arguments={}),
        Intent(kind="tool", tool="test.works", arguments={}),
        Intent(kind="done", summary="Done the working way"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{}]
    steps = jobs_module.list_steps(conn, job.id)
    assert [(s.tool, s.status) for s in steps] == [
        ("test.broken2", "failed"),
        ("test.works", "done"),
    ]


async def test_permanently_broken_tool_pauses_instead_of_burning_the_safety_limit(
    conn, project, storage, fake_media
):
    # Found live: a tool called repeatedly with the same (faulty) arguments
    # that raises a REAL error every time now pauses after repeat_threshold
    # consecutive errors already, for human intervention, instead of burning
    # the full safety limit -- the same principle as with duplicate/done
    # refusals.
    settings_module.update(conn, repeat_threshold=3)

    @registry.tool(
        name="test.always_broken", description="always raises an error",
        schema={"type": "object", "properties": {}}, role="reader", writes=False,
        label="Broken", history="Failing …",
    )
    def always_broken(ctx):
        raise RuntimeError("simply doesn't work")

    goal = "Try it forever"
    llm = FakeLLM(intents={goal: lambda history: Intent(
        kind="tool", tool="test.always_broken", arguments={}
    )})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert paused.status == "awaiting_confirmation"
    steps = jobs_module.list_steps(conn, job.id)
    assert len(steps) == 3  # the safety limit (20) was NOT burnt
    assert _consecutive_refusals(steps) == 3


async def test_safety_limit_stays_backstop_for_non_consecutive_errors(
    conn, project, storage, fake_media
):
    # max_steps stays the safety net when errors do NOT come in a row (here:
    # alternately successful/failing) -- the stagnation count then resets on
    # every success and never reaches the threshold.
    settings_module.update(conn, repeat_threshold=3, max_steps=6)
    calls = []

    def alternating(ctx, **kwargs):
        if len(calls) % 2 == 1:
            raise RuntimeError("sometimes doesn't work")
        return registry.Result(summary="ok")

    _register("test.sometimes_broken", writes=False, calls=calls, result_factory=alternating)
    goal = "Try it alternately"
    llm = FakeLLM(intents={goal: lambda history: Intent(
        kind="tool", tool="test.sometimes_broken", arguments={"n": len(history)}
    )})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"}, timeout=10.0)

    assert finished.status == "failed"
    assert "Safety limit" in finished.error


async def test_history_contains_file_id_of_generated_artifacts(conn, project, storage, fake_media):
    # Regression guard for a bug found live: the LLM used to see only a human
    # summary in the history ('Picture x generated') and had to guess the
    # file_id for a follow-up step (e.g. image.edit) -- it then took the title
    # instead of the real UUID. The history must contain the actual file_id.
    @registry.tool(
        name="test.makes_file",
        description="Makes a test file",
        schema={"type": "object", "properties": {}},
        role="editor",
        writes=False,
        label="Makes file",
        history="Making file …",
    )
    def makes_file(ctx):
        file = ctx.storage.new_file(
            ctx.project_id, path="", name="x.png", content=b"1", origin="generated", mime="image/png"
        )
        return registry.Result(artifacts=[file], summary='Picture "x" generated')

    goal = "Make a file and then do something with it"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.makes_file", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    [artifact] = jobs_module.list_artifacts(conn, job.id)
    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    assert artifact.file_id in history_entry["result"]


async def test_history_contains_the_real_ordinal_per_step(conn, project, storage, fake_media):
    # Found live (own eval run): _history_from_steps() used to give no ordinal
    # at all -- the display in the prompt (llm.py::_history_text) therefore
    # numbered by list position instead of the real, 0-based step ordinal that
    # source_step_ordinal(s) expects. A model that took over the displayed
    # number thus systematically referenced the wrong step.
    goal = "Two steps, then done"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="done", summary="Done!"),
    ]})
    _register("test.a", writes=False, calls=[])
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    third_call = llm.step_calls[2]
    ordinals = [e["ordinal"] for e in third_call["history"]]
    assert ordinals == [0, 1]


async def test_history_contains_result_data_not_only_summary(conn, project, storage, fake_media):
    # Regression guard for a bug found while modelling a scenario as a dry
    # run: Result.data (e.g. knowledge.search hits, table.compute figures)
    # didn't reach the history at all -- only the static Result.summary (e.g.
    # "5 hits found"). A follow-up step could thus never see the actual
    # content/figures, only how many there were.
    @registry.tool(
        name="test.with_data",
        description="Returns structured data",
        schema={"type": "object", "properties": {}},
        role="reader",
        writes=False,
        label="With data",
        history="Running …",
    )
    def with_data(ctx):
        return registry.Result(data={"number": 42, "text": "important content"}, summary="1 result")

    goal = "Use structured data"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.with_data", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    assert "42" in history_entry["result"]
    assert "important content" in history_entry["result"]


async def test_history_truncates_very_long_result_data(conn, project, storage, fake_media):
    # Without truncation e.g. knowledge.search with many/long hits would blow
    # up the history -- and with it every further LLM call -- without limit.
    @registry.tool(
        name="test.lots_of_data",
        description="Returns very long data",
        schema={"type": "object", "properties": {}},
        role="reader",
        writes=False,
        label="Lots of data",
        history="Running …",
    )
    def lots_of_data(ctx):
        return registry.Result(data={"text": "x" * 10_000}, summary="long")

    goal = "Use long data"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.lots_of_data", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    from assistant.job_runner import MAX_DATA_LENGTH_IN_HISTORY
    assert len(history_entry["result"]) < MAX_DATA_LENGTH_IN_HISTORY + 200 and "truncated" in history_entry["result"]


async def test_history_does_not_duplicate_data_identical_to_summary(
    conn, project, storage, fake_media
):
    # text.summarize sets both Result.summary (full text, for chaining via the
    # history) and Result.data={"summary": ...} (for the UI) to the same
    # content. Without deduplication the history would show the same text
    # twice.
    @registry.tool(
        name="test.twice",
        description="Returns an identical summary in both fields",
        schema={"type": "object", "properties": {}},
        role="reader",
        writes=False,
        label="Twice",
        history="Running …",
    )
    def twice(ctx):
        return registry.Result(data={"summary": "The text."}, summary="The text.")

    goal = "Use a doubled result"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.twice", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    assert history_entry["result"].count("The text.") == 1


async def test_start_with_big_plan_known_beforehand_pauses_at_once_synchronously(
    conn, project, storage, fake_media
):
    # Regression guard: the pause decision for an intent known beforehand must
    # be made synchronously in start(), not only in the background task --
    # otherwise a status query that follows right away (web route) still sees
    # the old state before the event loop even schedules the task.
    calls = []
    _register("test.writes3", writes=True, calls=calls)
    goal = "Make something (decided beforehand, big plan)"
    llm = FakeLLM()
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    beforehand = Intent(
        kind="tool", tool="test.writes3", arguments={},
        required_tools=["a", "b", "c", "d", "e", "f"],
    )
    runner.start(job.id, intent=beforehand)

    # No await/asyncio.sleep in between -- right after start() the paused
    # state must already be persisted.
    at_once = jobs_module.get(conn, job.id)
    assert at_once.status == "awaiting_confirmation"
    assert calls == []


async def test_start_with_small_plan_known_beforehand_runs_through_at_once(
    conn, project, storage, fake_media
):
    # Counter-check: without (or with a small) promise the same intent doesn't
    # pause, although it writes.
    calls = []
    _register("test.writes4", writes=True, calls=calls)
    goal = "Make something (decided beforehand, no big plan)"
    llm = FakeLLM(intents={goal: [Intent(kind="done", summary="Done!")]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    beforehand = Intent(kind="tool", tool="test.writes4", arguments={})
    runner.start(job.id, intent=beforehand)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{}]


async def test_question_ask_ends_job_and_posts_question_as_message(
    conn, project, storage, fake_media
):
    goal = "Make a chart"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="question.ask", arguments={"question": "Which values?"}),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    [step] = jobs_module.list_steps(conn, job.id)
    assert step.tool == "question.ask"
    assert step.status == "done"
    messages = threads_module.list_messages(conn, t.id)
    assert messages[-1].content == "Which values?"


async def test_start_with_intent_beforehand_does_not_call_next_step_for_first_step(
    conn, project, storage, fake_media
):
    calls = []
    _register("test.read2", writes=False, calls=calls)
    goal = "Read something (decided beforehand)"
    # The script only delivers the conclusion -- the first step comes as an
    # intent decided beforehand straight from start(), without calling
    # next_step() a second time for it.
    llm = FakeLLM(intents={goal: [Intent(kind="done", summary="Done!")]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    beforehand = Intent(kind="tool", tool="test.read2", arguments={})
    runner.start(job.id, intent=beforehand)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert len(calls) == 1
    # next_step() was only called for the conclusion (history with the step
    # run beforehand), not a second time for step 0.
    assert len(llm.step_calls) == 1


async def test_done_is_refused_when_promised_tool_is_missing(conn, project, storage, fake_media):
    # The LLM promises on the first step to need test.a AND test.b, but runs
    # only test.a and then reports "done" too early. The loop must refuse that
    # (not trust the LLM), persist a real failed step, and only really finish
    # after test.b was actually called.
    calls_a, calls_b = [], []
    _register("test.a", writes=False, calls=calls_a)
    _register("test.b", writes=False, calls=calls_b)
    goal = "Use test.a and test.b"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={}, required_tools=["test.a", "test.b"]),
        Intent(kind="done", summary="Done! (too early)"),
        Intent(kind="tool", tool="test.b", arguments={}),
        Intent(kind="done", summary="Now really done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls_a == [{}]
    assert calls_b == [{}]
    steps = jobs_module.list_steps(conn, job.id)
    tools_and_status = [(s.tool, s.status) for s in steps]
    assert ("test.a", "done") in tools_and_status
    assert ("test.b", "done") in tools_and_status
    # the too-early "done" report left a real, visible failed step -- no
    # silent abort, no false success message.
    refused = [s for s in steps if s.status == "failed"]
    assert len(refused) == 1
    assert "test.b" in refused[0].error
    messages = threads_module.list_messages(conn, t.id)
    assert messages[-1].content == "Now really done!"


async def test_done_is_refused_when_promised_count_not_reached(conn, project, storage, fake_media):
    # Found live: "give me 10 pictures" -- required_tools only checks whether
    # image.generate ran AT LEAST ONCE, not how often. After 2 successful but
    # different calls (no duplicate), "done" must not be accepted as long as
    # the promised count (3) isn't reached.
    calls = []
    _register("test.picture", writes=False, calls=calls)
    goal = "Make 3 pictures"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.picture", arguments={"title": "one"},
            required_tools=["test.picture"], required_counts={"test.picture": 3},
        ),
        Intent(kind="tool", tool="test.picture", arguments={"title": "two"}),
        Intent(kind="done", summary="Done! (too early, only 2 of 3)"),
        Intent(kind="tool", tool="test.picture", arguments={"title": "three"}),
        Intent(kind="done", summary="Now really done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{"title": "one"}, {"title": "two"}, {"title": "three"}]
    steps = jobs_module.list_steps(conn, job.id)
    refused = [s for s in steps if s.status == "failed"]
    assert len(refused) == 1
    assert "test.picture" in refused[0].error
    messages = threads_module.list_messages(conn, t.id)
    assert messages[-1].content == "Now really done!"


async def test_done_is_refused_when_promised_count_per_category_not_reached(
    conn, project, storage, fake_media
):
    # Found live: "3 kinds of tree, 2 pictures each" -- a plain total check (6)
    # accepted a lopsided split (e.g. 3 cherry, 1 apple). With a per-category
    # assignment "done" must be refused as long as ONE of the categories
    # doesn't have its own count yet -- even if the total is already right.
    calls = []
    _register("test.picture", writes=False, calls=calls)
    goal = "Make 2 pictures per kind of tree (walnut, cherry)"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.picture", arguments={"title": "w1"},
            required_tools=["test.picture"],
            required_counts={"test.picture": {"walnut": 2, "cherry": 2}},
            category="walnut",
        ),
        Intent(kind="tool", tool="test.picture", arguments={"title": "c1"}, category="cherry"),
        Intent(kind="tool", tool="test.picture", arguments={"title": "c2"}, category="cherry"),
        # The total (3) isn't enough yet for 2+2=4 -- but even if it were,
        # walnut still lacks one unit of its category.
        Intent(kind="done", summary="Done! (too early, walnut still missing)"),
        Intent(kind="tool", tool="test.picture", arguments={"title": "w2"}, category="walnut"),
        Intent(kind="done", summary="Now really done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert len(calls) == 4
    steps = jobs_module.list_steps(conn, job.id)
    categories = [s.category for s in steps if s.tool == "test.picture"]
    assert categories == ["walnut", "cherry", "cherry", "walnut"]
    refused = [s for s in steps if s.status == "failed"]
    assert len(refused) == 1
    assert "walnut" in refused[0].error
    messages = threads_module.list_messages(conn, t.id)
    assert messages[-1].content == "Now really done!"


async def test_done_without_promised_count_runs_as_before(conn, project, storage, fake_media):
    # Regression guard: without required_counts (the default case, None) the
    # behaviour stays unchanged -- only the presence check applies.
    calls = []
    _register("test.without_count", writes=False, calls=calls)
    goal = "Simple job without a count promise"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.without_count", arguments={},
            required_tools=["test.without_count"],
        ),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done"]


async def test_done_without_promised_tools_runs_as_before(conn, project, storage, fake_media):
    # Regression guard: without required_tools (the default case, None) the
    # behaviour stays unchanged -- no gate, "done" reported at once.
    calls = []
    _register("test.without_promise", writes=False, calls=calls)
    goal = "Simple job without a promise"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.without_promise", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done"]


async def test_next_step_gets_plan_status_proactively_without_being_refused_first(
    conn, project, storage, fake_media
):
    # The model should not learn about its own plan only after a "done"
    # refusal, but see BEFORE every further thinking step what it promised and
    # what of it is already done -- so it doesn't make the needless failed
    # attempts observed live in the first place, instead of only correcting
    # them afterwards.
    calls_a, calls_b = [], []
    _register("test.a", writes=False, calls=calls_a)
    _register("test.b", writes=False, calls=calls_b)
    goal = "Use test.a and test.b"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={}, required_tools=["test.a", "test.b"]),
        Intent(kind="tool", tool="test.b", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    # 1st thinking step (empty history, nothing promised yet): no plan status.
    assert llm.step_calls[0]["plan_status"] is None
    # 2nd thinking step (test.a already done, test.b still open): visible now
    # -- WITHOUT the model having to try "done" first and be refused (it
    # hasn't tried "done" at all yet).
    status_before_test_b = llm.step_calls[1]["plan_status"]
    assert status_before_test_b is not None
    assert "test.a" in status_before_test_b
    assert "test.b" in status_before_test_b


async def test_exact_duplicate_of_a_successful_step_is_refused(conn, project, storage, fake_media):
    # Found live: after a done refusal the LLM sometimes called the same,
    # already successful step again with BYTE-IDENTICAL arguments instead of
    # one of the still missing tools -- once repeated 4x (successful in the
    # end anyway), once 18x up to the safety limit (complete failure). An
    # exact duplicate of an already successful call must be refused WITHOUT
    # actually running the tool again -- unlike the general case "the same
    # tool with DIFFERENT arguments" (e.g. image.generate for several
    # different pictures), which must stay allowed.
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a twice with different arguments"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # exact duplicate
        Intent(kind="tool", tool="test.a", arguments={"x": 2}),  # different arguments -> allowed
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{"x": 1}, {"x": 2}]  # the duplicate was NOT run
    steps = jobs_module.list_steps(conn, job.id)
    tools_and_status = [(s.tool, s.status) for s in steps]
    assert tools_and_status.count(("test.a", "done")) == 2
    refused = [s for s in steps if s.status == "failed"]
    assert len(refused) == 1
    assert "test.a" in refused[0].error


async def test_duplicate_refusal_is_generic_when_something_is_still_missing(
    conn, project, storage, fake_media
):
    # Found live: the refusal message ALWAYS said "call a still missing tool
    # instead", even when nothing was missing any more -- here the opposite
    # case, where something really is still missing (the generic wording stays
    # right in this case).
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a twice (count 2)"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}, required_counts={"test.a": 2}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, count not reached yet
        Intent(kind="tool", tool="test.a", arguments={"x": 2}),  # second, different call
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    refused = [s for s in steps if s.tool == "system.duplicate_refused"]
    assert len(refused) == 1
    assert "Call a still missing tool instead" in refused[0].error


async def test_duplicate_refusal_says_done_when_nothing_is_missing(conn, project, storage, fake_media):
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a once"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, nothing promised/missing
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    refused = [s for s in steps if s.tool == "system.duplicate_refused"]
    assert len(refused) == 1
    assert "nothing left to do" in refused[0].error
    assert 'Answer in the next step with kind="done"' in refused[0].error
    assert "Call a still missing tool instead" not in refused[0].error


async def test_same_tool_with_different_arguments_is_no_duplicate(conn, project, storage, fake_media):
    # Regression guard for scenarios like "make 4 different pictures": several
    # calls of the SAME tool with different arguments must not be refused as a
    # duplicate.
    calls = []
    _register("test.several", writes=False, calls=calls)
    goal = "Call test.several three times with different arguments"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.several", arguments={"n": 1}),
        Intent(kind="tool", tool="test.several", arguments={"n": 2}),
        Intent(kind="tool", tool="test.several", arguments={"n": 3}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{"n": 1}, {"n": 2}, {"n": 3}]
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done", "done", "done"]


def _register_update_tool(name, calls, storage=None):
    @registry.tool(
        name=name, description="Test tool with update",
        schema={"type": "object", "properties": {}}, role="editor", writes=True,
        label=name, history=f"{name} running …",
    )
    def _function(ctx, **kwargs):
        calls.append(kwargs)
        update_file_id = kwargs.get("update_file_id")
        if update_file_id:
            file = ctx.storage.update(update_file_id, content=b"new content")
            return registry.Result(artifacts=[file], summary=f"{name} updated")
        return registry.Result(summary=f"{name} done")

    return _function


async def test_update_runs_at_once_without_pause(conn, project, storage, fake_media):
    # An update doesn't pause any more -- it runs at once like any other step,
    # the version goes up directly.
    calls = []
    _register_update_tool("test.updates", calls)
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"old content", origin="generated"
    )
    goal = "Update a file"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.updates",
            arguments={"update_file_id": file.id},
        ),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert calls == [{"update_file_id": file.id}]
    [step] = jobs_module.list_steps(conn, job.id)
    assert step.status == "done"
    assert storage.get_file(file.id).current_version == 2
    result_data = json.loads(step.result_json)
    assert result_data["update"]["file_id"] == file.id
    assert result_data["update"]["previous_version"] == 1
    assert "-old content" in "\n".join(result_data["update"]["diff_lines"])
    assert "+new content" in "\n".join(result_data["update"]["diff_lines"])


async def test_plan_threshold_from_settings_is_used_live(conn, project, storage, fake_media):
    # The threshold lives in the database, not in a fixed constant -- a plan
    # with only 2 tools normally does NOT pause (default 5), but it does as
    # soon as the setting is lowered to 1.
    settings_module.update(conn, plan_threshold=1)
    calls = []
    _register("test.plan_threshold_a", writes=False, calls=calls)
    _register("test.plan_threshold_b", writes=False, calls=calls)
    goal = "Small plan, but above the lowered threshold"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.plan_threshold_a", arguments={},
            required_tools=["test.plan_threshold_a", "test.plan_threshold_b"],
        ),
        Intent(kind="tool", tool="test.plan_threshold_b", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "failed"})

    assert paused.status == "awaiting_confirmation"
    assert calls == []


async def test_max_steps_from_settings_is_used_live(conn, project, storage, fake_media):
    # The same for the safety net: with max_steps=2 a permanently failing tool
    # must abort after 2 instead of 20 steps.
    settings_module.update(conn, max_steps=2)

    @registry.tool(
        name="test.always_broken_settings", description="always raises an error",
        schema={"type": "object", "properties": {}}, role="reader", writes=False,
        label="Broken", history="Failing …",
    )
    def always_broken(ctx):
        raise RuntimeError("simply doesn't work")

    goal = "Try it forever, but with a lowered limit"
    llm = FakeLLM(intents={goal: lambda history: Intent(
        kind="tool", tool="test.always_broken_settings", arguments={}
    )})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"}, timeout=10.0)

    assert finished.status == "failed"
    assert "Safety limit" in finished.error
    steps = jobs_module.list_steps(conn, job.id)
    assert len(steps) == 2


async def test_update_diff_reaches_history_for_next_thinking_step(
    conn, project, storage, fake_media
):
    # The model must see the DIFF of its own update, not just "updated" --
    # otherwise it can never notice itself when it unintentionally removed
    # content.
    calls = []
    _register_update_tool("test.diff_feedback", calls)
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"old line", origin="generated"
    )
    goal = "Update, then do something more"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.diff_feedback",
            arguments={"update_file_id": file.id},
        ),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    assert "-old line" in history_entry["result"]
    assert "+new content" in history_entry["result"]


async def test_several_updates_in_the_same_job_without_pause(conn, project, storage, fake_media):
    # Under the old diff gate this needed several confirmation clicks (one
    # campaign scenario: 9 clicks for a single correction). Now any number of
    # updates of the same file run through in the same job without any pause.
    calls = []
    _register_update_tool("test.updates2", calls)
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"v1", origin="generated"
    )
    goal = "Update twice"
    llm = FakeLLM(intents={goal: [
        Intent(
            kind="tool", tool="test.updates2",
            arguments={"update_file_id": file.id},
        ),
        Intent(
            kind="tool", tool="test.updates2",
            arguments={"update_file_id": file.id, "again": True},
        ),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert len(calls) == 2
    steps = jobs_module.list_steps(conn, job.id)
    assert [s.status for s in steps] == ["done", "done"]
    assert storage.get_file(file.id).current_version == 3
    first_result = json.loads(steps[0].result_json)
    second_result = json.loads(steps[1].result_json)
    assert first_result["update"]["previous_version"] == 1
    assert second_result["update"]["previous_version"] == 2


def _step(tool: str, ordinal: int = 0, status: str = "done") -> jobs_module.JobStep:
    return jobs_module.JobStep(
        id=f"s{ordinal}", job_id="job", ordinal=ordinal, tool=tool,
        arguments_json="{}", status=status, reason=None, result_json=None,
        started_at=None, finished_at=None, error=None,
    )


def test_consecutive_refusals_counts_only_trailing():
    steps = [
        _step("test.a", 0),
        _step("system.duplicate_refused", 1, status="failed"),
        _step("test.b", 2),
        _step("system.done_refused", 3, status="failed"),
        _step("system.duplicate_refused", 4, status="failed"),
    ]

    assert _consecutive_refusals(steps) == 2


def test_consecutive_refusals_counts_mixed_series():
    # Found live: a model got lost sometimes in duplicate refusals, sometimes
    # in done refusals -- both kinds must count TOGETHER as one continuous
    # stagnation series, not as two separate counts resetting each other.
    steps = [
        _step("test.a", 0),
        _step("system.duplicate_refused", 1, status="failed"),
        _step("system.duplicate_refused", 2, status="failed"),
        _step("system.done_refused", 3, status="failed"),
        _step("system.done_refused", 4, status="failed"),
    ]

    assert _consecutive_refusals(steps) == 4


def test_consecutive_refusals_counts_real_tool_errors():
    # Found live: a REAL tool call failing repeatedly (e.g. an invalid LoRA
    # name -> 500 from the gateway) used NOT to count towards the stagnation
    # series -- only the two system.* markers did. Every step with
    # status="failed" must count, whatever the tool name.
    steps = [
        _step("image.generate", 0),
        _step("image.generate", 1, status="failed"),
        _step("image.generate", 2, status="failed"),
    ]

    assert _consecutive_refusals(steps) == 2


def test_consecutive_refusals_zero_without_hits():
    assert _consecutive_refusals([]) == 0
    assert _consecutive_refusals([_step("test.a", 0)]) == 0


async def test_stagnation_hint_appears_proactively_from_first_refusal(
    conn, project, storage, fake_media
):
    # Like _plan_status_text: the model should see its own stagnation RIGHT
    # from the first refusal, not only once the hard threshold applies --
    # gives it the chance to correct itself.
    settings_module.update(conn, repeat_threshold=5)
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a repeatedly with the same arguments"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    # 1st and 2nd thinking step (no refusal happened yet): no hint.
    assert llm.step_calls[0]["stagnation_hint"] is None
    assert llm.step_calls[1]["stagnation_hint"] is None
    # 3rd thinking step (after the one refusal): visible now.
    hint = llm.step_calls[2]["stagnation_hint"]
    assert hint is not None
    assert "1" in hint


async def test_stagnation_pause_on_reaching_the_threshold(conn, project, storage, fake_media):
    # Found live: a model repeated the same, already refused call 17 times in
    # a row until max_steps applied. Instead of burning the safety limit, the
    # job now pauses after repeat_threshold consecutive refusals already --
    # for human intervention (resume()).
    settings_module.update(conn, repeat_threshold=3)
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a repeatedly with the same arguments"

    def script(history):
        return Intent(kind="tool", tool="test.a", arguments={"x": 1})

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert paused.status == "awaiting_confirmation"
    assert paused.confirmed_at is None  # no plan approval -- a different kind of pause
    steps = jobs_module.list_steps(conn, job.id)
    assert not any(s.status == "proposed" for s in steps)  # nothing confirmed is waiting
    assert _consecutive_refusals(steps) == 3
    assert len(calls) == 1  # only the first, successful call actually ran


async def test_stagnation_pause_on_repeated_real_tool_errors(
    conn, project, storage, fake_media
):
    # Found live: a model repeatedly used an invalid LoRA name, every attempt
    # failed with a REAL tool error (no duplicate, no done refusal) -- the
    # stagnation recovery of the time never applied, the job ran on until a
    # hard crash instead of pausing in time.
    settings_module.update(conn, repeat_threshold=3)
    calls = []

    def always_broken(ctx, **kwargs):
        raise ValueError("Always broken")

    _register("test.broken", writes=False, calls=calls, result_factory=always_broken)
    goal = "Call test.broken repeatedly"

    def script(history):
        return Intent(kind="tool", tool="test.broken", arguments={})

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert paused.status == "awaiting_confirmation"
    assert paused.confirmed_at is None
    steps = jobs_module.list_steps(conn, job.id)
    assert not any(s.status == "proposed" for s in steps)
    assert _consecutive_refusals(steps) == 3
    assert all(s.tool == "test.broken" for s in steps)  # real errors, no system.* markers


async def test_thinking_step_error_becomes_visible_step_instead_of_aborting_job(
    conn, project, storage, fake_media
):
    # Found live: next_step() (e.g. a 422 from the gateway because the model
    # returned no JSON matching the schema) used to be caught by NO inner
    # try/except -- the exception ran straight into the outer handler and
    # ended the WHOLE job at once, without a visible step and without a chance
    # of stagnation recovery/retry -- unlike real tool errors.
    settings_module.update(conn, repeat_threshold=3)
    goal = "Goal whose thinking step fails"

    def broken_thinking_step(history):
        raise RuntimeError("Gateway error (422): JSON validation failed")

    llm = FakeLLM(intents={goal: broken_thinking_step})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert paused.status == "awaiting_confirmation"  # not "failed" -- no job abort
    steps = jobs_module.list_steps(conn, job.id)
    assert len(steps) == 3
    assert all(s.status == "failed" for s in steps)
    assert all("422" in (s.error or "") for s in steps)


async def test_stagnation_pause_on_repeated_done_refusals(conn, project, storage, fake_media):
    # Found live (a real campaign): a model promised a tool that didn't fit the
    # actual goal at all and never called it -- "done" was then refused again
    # and again up to the safety limit (20 steps), without the stagnation
    # recovery of the time (only for duplicate series) ever applying.
    settings_module.update(conn, repeat_threshold=3)
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Use test.a and test.never_called"

    def script(history):
        if not history:
            return Intent(
                kind="tool", tool="test.a", arguments={},
                required_tools=["test.a", "test.never_called"],
            )
        return Intent(kind="done", summary="Done!")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert paused.status == "awaiting_confirmation"
    assert paused.confirmed_at is None
    steps = jobs_module.list_steps(conn, job.id)
    assert not any(s.status == "proposed" for s in steps)
    assert _consecutive_refusals(steps) == 3
    assert steps[-1].tool == "system.done_refused"


async def test_resume_continues_job_after_stagnation_pause(conn, project, storage, fake_media):
    settings_module.update(conn, repeat_threshold=2)
    calls = []
    _register("test.a", writes=False, calls=calls)
    goal = "Call test.a repeatedly"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, count 1
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, count 2 -> pause
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    paused = await _wait_until(conn, job.id, {"awaiting_confirmation"})
    assert paused.status == "awaiting_confirmation"

    runner.resume(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    assert finished.confirmed_at is None  # resume() is no plan approval like confirm()


def _csv_result_factory(content: bytes):
    def factory(ctx, **kwargs):
        file = ctx.storage.new_file(
            ctx.project_id, path="", name="test.csv", content=content, origin="generated", mime="text/csv",
        )
        return registry.Result(artifacts=[file], summary="csv created")
    return factory


async def test_capability_finding_reaches_result_json_and_history(conn, project, storage, fake_media):
    calls = []
    _register(
        "test.csv_broken", writes=True, calls=calls,
        result_factory=_csv_result_factory(b"a,b\n1,2\n3\n"),
    )
    goal = "Create a CSV"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.csv_broken", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    steps = jobs_module.list_steps(conn, job.id)
    result_data = json.loads(steps[0].result_json)
    [finding] = result_data["capabilities"]
    assert finding["name"] == "table.check_csv_well_formed"
    assert finding["ok"] is False

    second_call = llm.step_calls[1]
    [history_entry] = second_call["history"]
    assert "Check" in history_entry["result"]
    assert "PROBLEM" in history_entry["result"]


async def test_capabilities_without_match_add_no_key(conn, project, storage, fake_media):
    calls = []
    _register("test.text", writes=True, calls=calls)  # no artifact, no capability matches
    goal = "Do something simple"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.text", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"done", "failed"})

    steps = jobs_module.list_steps(conn, job.id)
    result_data = json.loads(steps[0].result_json)
    assert "capabilities" not in result_data


async def test_resume_with_hint_is_used_once(conn, project, storage, fake_media):
    # A hint the person typed in reaches EXACTLY the next thinking step and is
    # discarded afterwards -- no lasting job state.
    settings_module.update(conn, repeat_threshold=2)
    calls_a, calls_b = [], []
    _register("test.a", writes=False, calls=calls_a)
    _register("test.b", writes=False, calls=calls_b)
    goal = "Call test.a repeatedly"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, count 1
        Intent(kind="tool", tool="test.a", arguments={"x": 1}),  # duplicate, count 2 -> pause
        Intent(kind="tool", tool="test.b", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    await _wait_until(conn, job.id, {"awaiting_confirmation"})

    runner.resume(job.id, hint="Use test.b instead of test.a")
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    hint_after_pause = llm.step_calls[3]["stagnation_hint"]
    assert hint_after_pause is not None
    assert "Use test.b instead of test.a" in hint_after_pause
    hint_afterwards = llm.step_calls[4]["stagnation_hint"]
    assert hint_afterwards is None  # once -- discarded afterwards


async def test_tool_gets_goal_and_thread_context_in_context(conn, project, storage, fake_media):
    # Tools that need the job's context (e.g. text.summarize_chat) must
    # actually get Context.goal/thread_context filled in -- before, a tool only
    # knew its own arguments.
    calls = []

    def _factory(ctx, **kwargs):
        return registry.Result(
            summary="ok", data={"goal": ctx.goal, "thread_context": ctx.thread_context},
        )

    _register("test.mirror", writes=False, calls=calls, result_factory=_factory)
    t = _thread(conn, project)
    threads_module.add_message(conn, t.id, role="user", content="Earlier question")
    goal = "Call test.mirror"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.mirror", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    mirror_step = next(s for s in steps if s.tool == "test.mirror")
    result = json.loads(mirror_step.result_json)
    assert result["data"]["goal"] == goal
    assert "Earlier question" in result["data"]["thread_context"]


async def test_tool_gets_previous_results_only_for_finished_steps(
    conn, project, storage, fake_media,
):
    calls = []
    _register(
        "test.a", writes=False, calls=calls,
        result_factory=lambda ctx, **kw: registry.Result(summary="a done", data={"value": 1}),
    )

    def _mirror_factory(ctx, **kwargs):
        return registry.Result(summary="ok", data={"previous": ctx.previous_results})

    _register("test.mirror", writes=False, calls=calls, result_factory=_mirror_factory)

    goal = "Call test.a, then test.mirror"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="test.a", arguments={}),
        Intent(kind="tool", tool="test.mirror", arguments={}),
        Intent(kind="done", summary="Done!"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done"
    steps = jobs_module.list_steps(conn, job.id)
    mirror_step = next(s for s in steps if s.tool == "test.mirror")
    result = json.loads(mirror_step.result_json)
    previous = result["data"]["previous"]
    assert len(previous) == 1
    assert previous[0]["tool"] == "test.a"
    assert previous[0]["data"] == {"value": 1}


# ---------------------------------------------------------------- cancelling (for other apps: /api/v1/jobs/{id}/cancel)

async def test_a_job_that_fails_ends_as_failed(conn, storage, project, fake_media):
    """The error path sets the job's status through the cancel guard -- found by the live evals: a broken call there
    left jobs 'running' forever."""
    class Broken(FakeLLM):
        async def next_step(self, *a, **kw):
            raise RuntimeError("the model server is gone")
    t = _thread(conn, project)
    runner = JobRunner(conn, storage, Broken(), fake_media)
    job = runner.create(t.id, project.id, "anything")
    runner.start(job.id, intent=Intent(kind="tool", tool="cancel.slow_tool_missing", arguments={}))
    # since unknown tools are a step error (not an abort), the broken model server is what ends it: as failed, or
    # paused for the person -- never left "running"
    done = await _wait_until(conn, job.id, ("failed", "done", "awaiting_confirmation"))
    assert done.status in ("failed", "awaiting_confirmation")


async def test_cancel_stops_before_the_next_step(conn, storage, project):
    calls = []
    gate = asyncio.Event()

    @registry.tool(name="cancel.slow", description="Test tool", schema={"type": "object", "properties": {}},
                   label="slow", history="slow …")
    async def _slow(ctx, **kwargs):
        calls.append(1)
        await gate.wait()
        return registry.Result(summary="slow done")

    goal = "do slow things"
    llm = FakeLLM(intents={goal: [Intent(kind="tool", tool="cancel.slow", arguments={"n": i}) for i in range(5)]})
    t = _thread(conn, project)
    runner = JobRunner(conn, storage, llm, None)
    job = runner.create(t.id, project.id, goal)
    runner.start(job.id)
    for _ in range(200):
        if calls:
            break
        await asyncio.sleep(0.01)
    assert runner.cancel(job.id) is True
    gate.set()                                   # the running step finishes ...
    await asyncio.sleep(0.2)
    assert jobs_module.get(conn, job.id).status == "cancelled"
    assert len(calls) == 1                       # ... but no further step starts
    assert runner.cancel(job.id) is False        # ended already
    registry.unregister_where(lambda d: d.name == "cancel.slow")


async def test_cancel_a_waiting_job(conn, storage, project, fake_llm, fake_media):
    t = _thread(conn, project)
    runner = JobRunner(conn, storage, fake_llm, fake_media)
    job = runner.create(t.id, project.id, "x")
    jobs_module.set_status(conn, job.id, "awaiting_confirmation")
    assert runner.cancel(job.id) is True and jobs_module.get(conn, job.id).status == "cancelled"


async def test_a_tool_name_without_its_provider_is_a_step_error_with_a_hint(conn, project, storage, fake_media):
    # Found live 2026-12-11: the model called "run_python" (the hub registers it as "code.run_python") and the
    # KeyError ended the whole job. Now a failed step naming the right tool, and the model goes on.
    calls = []
    _register("code.run_python_test", writes=False, calls=calls)

    goal = "Compute it"
    llm = FakeLLM(intents={goal: [
        Intent(kind="tool", tool="run_python_test", arguments={}),
        Intent(kind="tool", tool="code.run_python_test", arguments={}),
        Intent(kind="done", summary="Done"),
    ]})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)

    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"done", "failed"})

    assert finished.status == "done" and calls == [{}]
    first, second = jobs_module.list_steps(conn, job.id)
    assert first.status == "failed" and "code.run_python_test" in first.error
    assert second.status == "done"


async def test_an_error_outside_the_tool_ends_the_job_as_failed(conn, storage, project, fake_media, monkeypatch):
    """The outer error path (anything outside a tool's own run) sets 'failed' through the cancel guard."""
    calls = []
    _register("test.never_reached", writes=False, calls=calls)

    def broken_context(**kw):
        raise RuntimeError("storage is gone")

    monkeypatch.setattr(registry, "Context", broken_context)
    t = _thread(conn, project)
    runner = JobRunner(conn, storage, FakeLLM(), fake_media)
    job = runner.create(t.id, project.id, "anything")
    runner.start(job.id, intent=Intent(kind="tool", tool="test.never_reached", arguments={}))
    done = await _wait_until(conn, job.id, ("failed", "done"))
    assert done.status == "failed" and "storage is gone" in (done.error or "") and calls == []


async def test_a_cancel_while_the_model_thinks_runs_nothing_it_decided(conn, storage, project, fake_media):
    # Found live 2026-12-11: cancelled during the thinking step, the job still started the tool it had decided on.
    calls = []
    _register("test.after_cancel", writes=False, calls=calls)
    gate = asyncio.Event()

    class Slow(FakeLLM):
        async def next_step(self, *a, **kw):
            await gate.wait()
            return Intent(kind="tool", tool="test.after_cancel", arguments={})

    class Hub:
        declined = []

        async def refresh(self):
            pass

        async def decline_for_job(self, job_id):
            Hub.declined.append(job_id)

    t = _thread(conn, project)
    runner = JobRunner(conn, storage, Slow(), fake_media, hub=Hub())
    job = runner.create(t.id, project.id, "do it")
    runner.start(job.id)
    await asyncio.sleep(0.05)
    assert runner.cancel(job.id)
    gate.set()
    await asyncio.sleep(0.1)
    assert calls == [] and jobs_module.list_steps(conn, job.id) == []
    assert jobs_module.get(conn, job.id).status == "cancelled"
    assert Hub.declined == [job.id]                          # its open questions in ai-serve are answered no


async def test_done_with_invented_figures_is_asked_once_more(conn, project, storage, fake_media):
    # Found live 2026-12-11: the model read an article that didn't name the year and answered "1872, 33 m" anyway.
    calls = []
    _register("test.read", writes=False, calls=calls,
              result_factory=lambda ctx, **kw: registry.Result(summary="Roter Sand: built 1883-1885, 52.5 m"))
    goal = "When was the lighthouse built?"
    answers = []

    def script(history):
        if not any(h.get("tool") == "test.read" for h in history if isinstance(h, dict)) and not answers:
            answers.append("tool")
            return Intent(kind="tool", tool="test.read", arguments={})
        if len(answers) == 1:
            answers.append("invented")
            return Intent(kind="done", summary="Built in 1872, 33 m tall.")
        answers.append("fixed")
        return Intent(kind="done", summary="Built 1883-1885, 52.5 m tall.")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert finished.status == "done" and answers == ["tool", "invented", "fixed"]
    steps = jobs_module.list_steps(conn, job.id)
    check = [s for s in steps if s.tool == "system.answer_check"]
    assert len(check) == 1 and check[0].status == "failed"
    assert "1872" in check[0].error and "33" in check[0].error and "52" not in check[0].error
    assert threads_module.list_messages(conn, t.id)[-1].content == "Built 1883-1885, 52.5 m tall."


async def test_the_figure_check_asks_only_once(conn, project, storage, fake_media):
    goal = "Estimate something"
    rounds = []

    def script(history):
        rounds.append(1)
        return Intent(kind="done", summary="About 4200 people.")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})

    assert finished.status == "done" and len(rounds) == 2
    # the second answer stands, but says openly which figures no source gave (found live 2026-12-11)
    last = threads_module.list_messages(conn, t.id)[-1].content
    assert last.startswith("About 4200 people.") and "4200" in last.split("\n\n", 1)[1]
    assert "source" in last.split("\n\n", 1)[1]


async def test_the_note_on_unsourced_figures_follows_the_goals_language(conn, project, storage, fake_media):
    goal = "Wie hoch ist der Turm ungefähr?"

    def script(history):
        return Intent(kind="done", summary="Etwa 44 Meter.")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})
    last = threads_module.list_messages(conn, t.id)[-1].content
    assert last.startswith("Etwa 44 Meter.") and "Quelle" in last and "44" in last.split("\n\n", 1)[1]


async def test_grounded_figures_finish_at_once(conn, project, storage, fake_media):
    goal = "What is 2026 minus 1883?"

    def script(history):
        return Intent(kind="done", summary="2026 minus 1883 -- see the goal.")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _wait_until(conn, job.id, {"awaiting_confirmation", "done", "failed"})
    assert finished.status == "done"
    assert not any(s.tool == "system.answer_check" for s in jobs_module.list_steps(conn, job.id))
