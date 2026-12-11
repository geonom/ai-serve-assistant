"""Keeps running reply streams in memory until they are finished and persisted in the database.

Deliberately not a job system -- that is the job runner, for jobs with tools, several steps and restart ability.
Plain chat doesn't need persistence across a process restart yet: if the server goes down during a stream, the
person's message is already stored (it is written before the run starts) -- only the unfinished reply is lost and can
be fetched again by sending once more.

A run started with offer_job lets the model begin its answer with JOB_MARKER instead of answering: `decided` is set as
soon as the first words show which it is (status "job", or text flowing). The caller waits for that and only then runs
the slow decision step -- a plain conversation never pays for it.

A run can be stopped (the stop button, or the person sending the next message): the text so far is kept, marked as
cut off, and the model server stops writing because the stream is closed.
"""
import asyncio
import sqlite3
import uuid
from dataclasses import dataclass, field

from assistant import threads as threads_module
from assistant.llm import LLM, marker_state
from assistant.tools import registry as registry_module

STOPPED_MARK = " …"


@dataclass
class Run:
    id: str
    thread_id: str
    text: str = ""
    status: str = "running"  # running | done | stopped | failed | job
    error: str = ""
    event: asyncio.Event = field(default_factory=asyncio.Event)
    decided: asyncio.Event = field(default_factory=asyncio.Event)
    task: "asyncio.Task | None" = None


class RunRegistry:
    def __init__(self, conn: sqlite3.Connection, llm: LLM):
        self.conn = conn
        self.llm = llm
        self._runs: dict[str, Run] = {}

    def start(self, thread_id: str, offer_job: bool = False, extra_note: str | None = None) -> Run:
        """extra_note: put in front of the latest message for the model only (e.g. the files of earlier jobs)."""
        run = Run(id=uuid.uuid4().hex[:8], thread_id=thread_id)
        if not offer_job:
            run.decided.set()
        self._runs[run.id] = run
        run.task = asyncio.create_task(self._execute(run, offer_job, extra_note))
        return run

    def get(self, run_id: str) -> Run:
        return self._runs[run_id]

    async def stop(self, run_id: str) -> bool:
        run = self._runs.get(run_id)
        if run is None or run.status != "running" or run.task is None:
            return False
        run.task.cancel()
        try:
            await run.task
        except asyncio.CancelledError:
            pass
        return True

    async def stop_thread(self, thread_id: str) -> None:
        """The person wrote again: a reply still being written in this conversation stops where it is."""
        for run in list(self._runs.values()):
            if run.thread_id == thread_id and run.status == "running":
                await self.stop(run.id)

    async def _execute(self, run: Run, offer_job: bool, extra_note: str | None) -> None:
        buffer = ""
        try:
            history = [
                {"role": m.role, "content": m.content}
                for m in threads_module.list_messages(self.conn, run.thread_id)
            ]
            thread = threads_module.get(self.conn, run.thread_id)
            system_prompt_extra = threads_module.effective_system_prompt(self.conn, thread)
            stream = self.llm.reply(
                history, system_prompt_extra=system_prompt_extra, tools=registry_module.all(),
                offer_job=offer_job, note=extra_note,
            )
            try:
                async for delta in stream:
                    if not run.decided.is_set():
                        buffer += delta
                        state = marker_state(buffer)
                        if state == "open":
                            continue
                        if state == "job":
                            run.status = "job"
                            run.decided.set()
                            run.event.set()
                            return
                        run.decided.set()
                        delta, buffer = buffer, ""
                    run.text += delta
                    run.event.set()
            finally:
                await stream.aclose()    # closes the request: the model server stops writing
            if not run.decided.is_set():           # the whole answer was a prefix of the marker (e.g. empty)
                run.text += buffer
                run.decided.set()
            threads_module.add_message(self.conn, run.thread_id, "assistant", run.text)
            run.status = "done"
        except asyncio.CancelledError:
            if run.text:
                threads_module.add_message(self.conn, run.thread_id, "assistant", run.text + STOPPED_MARK)
            run.status = "stopped"
        except Exception as exc:  # noqa: BLE001 -- every error should become visible in the UI
            run.status = "failed"
            run.error = str(exc)
        run.decided.set()
        run.event.set()
