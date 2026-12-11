"""Runs ONE repetition of a scenario against the real gateway. Direct Python orchestration, no HTTP layer -- the same
pattern as tests/conftest.py's `ctx` fixture, only with real objects instead of fakes (GatewayLLM/GatewayMediaClient
instead of FakeLLM/FakeMediaClient).

Messages refer to uploaded files as '[file_id=... name=...]', the notation the system already uses for earlier job
artifacts in the thread context (see assistant/job_runner.py::_thread_context_text and the system text about it in
assistant/llm.py) -- no new mechanism, the existing one reused.
"""
import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import assistant.tools  # noqa: F401 -- side effect: registers every tool
from assistant import db as db_module
from assistant import jobs as jobs_module
from assistant import projects as projects_module
from assistant import threads as threads_module
from assistant.job_runner import JobRunner, _thread_context_text
from assistant.knowledge import index as index_module
from assistant.llm import GatewayLLM
from assistant.media_client import GatewayMediaClient
from assistant.storage import Storage
from assistant.tools import registry

from evals import fixtures


@dataclass
class StepRecord:
    ordinal: int
    tool: str
    status: str
    arguments: dict
    result: dict | None
    error: str | None


@dataclass
class RunResult:
    goal_per_message: list[str] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    job_status_per_message: list[str | None] = field(default_factory=list)
    intervention_needed: bool = False
    timed_out: bool = False
    error: str | None = None  # an exception during the run
    # For checks that must read actual file content (e.g. whether a generated report holds the right numbers) -- the
    # run's own, still open connection/storage, nothing to rebuild.
    storage: Storage | None = None
    # message index -> reply text, for messages the first decision classified as kind="conversation"/"done" (no job, no
    # steps). Found live: a question which image fits best was plausibly answered as plain conversation -- a
    # legitimate result, not an automatic failure, but it must stay checkable (was the right image named?).
    conversation_replies: dict = field(default_factory=dict)
    # message index -> the answer the person really sees for kind="conversation": the web layer streams it from
    # llm.reply() (assistant/web/runs.py), while conversation_replies holds only the decision's summary/reason -- kept
    # as the German original records it, so both arms stay comparable. Found 2026-12-11: the reason sentence said
    # "I am analyzing the images ..." while the real reply named the right image every time.
    user_replies: dict = field(default_factory=dict)
    # file name -> file_id of this run's uploaded fixtures -- for checks that must find one particular file_id only
    # known at run time (e.g. "was EXACTLY the right choice image referenced?").
    file_ids: dict = field(default_factory=dict)


async def _build_environment(base_path: Path):
    (base_path / "projects").mkdir(parents=True, exist_ok=True)
    conn = db_module.connect(base_path / "assistant.db")
    storage = Storage(conn, base_path / "projects")
    llm = GatewayLLM()
    media = GatewayMediaClient()
    runner = JobRunner(conn, storage, llm, media)
    project = projects_module.create(conn, name="Eval", kind="personal")
    thread = threads_module.create(conn, project.id, title="Eval run")
    return conn, storage, llm, media, runner, project, thread


async def _upload_fixtures(conn, storage, media, embed_model, project_id: str, filenames: list[str]) -> dict[str, str]:
    # file name -> file_id, to put into message texts as '[file_id=... name=...]'. Indexed like a real upload
    # (assistant/web/routes.py's upload) -- but SYNCHRONOUSLY instead of as a background task, so knowledge.search is
    # sure to find the content at the first decision; no race.
    ids = {}
    for name in filenames:
        path = fixtures.FIXTURES_DIR / name
        mime = {".pdf": "application/pdf", ".wav": "audio/wav", ".png": "image/png"}[path.suffix]
        file = storage.new_file(project_id, path="", name=name, content=path.read_bytes(), origin="upload", mime=mime)
        if mime in index_module.SUPPORTED_MIMES:
            await index_module.index_file(conn, storage, media, file, embed_model)
        ids[name] = file.id
    return ids


async def _wait_for_job(conn, runner: JobRunner, job_id: str, timeout_s: float) -> tuple[jobs_module.Job, bool, bool]:
    """Returns (job, intervention_needed, timed_out)."""
    start = time.monotonic()
    while True:
        job = jobs_module.get(conn, job_id)
        if job.status == "awaiting_confirmation":
            steps = jobs_module.list_steps(conn, job_id)
            if not steps:
                # The initial plan confirmation gate (plan_threshold) -- a real person would click "Go" here. Not a
                # reliability failure, purely mechanical.
                runner.confirm(job_id)
            else:
                # A real stagnation pause -- counts as "not finished without intervention"; the run ends here for this
                # message. Note: JobRunner.start() pauses at the plan gate WITH one "proposed" step, so that pause also
                # lands here and counts as an intervention. Kept as in the German original so results stay
                # comparable; confirming when every step is "proposed" would treat it as the mechanical gate.
                return job, True, False
        elif job.status in ("done", "failed"):
            return job, False, False
        if time.monotonic() - start > timeout_s:
            return job, True, True
        await asyncio.sleep(1.0)


async def run_scenario_once(scenario, base_path: Path, timeout_s: float = 900.0) -> RunResult:
    result = RunResult()
    try:
        conn, storage, llm, media, runner, project, thread = await _build_environment(base_path)
        result.storage = storage
        file_ids = await _upload_fixtures(conn, storage, media, runner.embed_model, project.id, scenario.fixtures)
        result.file_ids = file_ids

        for message_index, make_message in enumerate(scenario.messages):
            content = make_message(file_ids)
            result.goal_per_message.append(content)

            thread_context = _thread_context_text(conn, thread.id)
            threads_module.add_message(conn, thread.id, role="user", content=content)
            intent = await llm.next_step(
                content, registry.all(), history=[], system_prompt_extra=None, thread_context=thread_context,
            )
            if intent.kind != "tool":
                # Found live: a plain conversation reply (e.g. to an image choice question) is a legitimate result,
                # NOT an automatic failure -- its text is recorded and stays checkable (see
                # checks.correct_item_chosen) instead of being thrown away. Mirrors the web layer's own reply text.
                result.conversation_replies[message_index] = intent.summary or intent.reason or ""
                if intent.kind == "conversation":
                    text = ""
                    async for delta in llm.reply([{"role": "user", "content": content}], tools=registry.all()):
                        text += delta
                    result.user_replies[message_index] = text
                result.job_status_per_message.append(intent.kind)
                continue

            job = runner.create(thread_id=thread.id, project_id=project.id, goal=content)
            runner.start(job.id, intent=intent)
            job, intervention, timed_out = await _wait_for_job(conn, runner, job.id, timeout_s)
            result.job_status_per_message.append(job.status)
            result.intervention_needed = result.intervention_needed or intervention
            result.timed_out = result.timed_out or timed_out

            for s in jobs_module.list_steps(conn, job.id):
                result.steps.append(StepRecord(
                    ordinal=s.ordinal, tool=s.tool, status=s.status,
                    arguments=_load_json(s.arguments_json),
                    result=_load_json(s.result_json),
                    error=s.error,
                ))
    except Exception as exc:  # noqa: BLE001 -- one run must not abort the whole suite
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def _load_json(text: str | None):
    if not text:
        return None
    return json.loads(text)
