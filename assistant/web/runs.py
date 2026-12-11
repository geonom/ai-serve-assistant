"""Keeps running reply streams in memory until they are finished and persisted in the database.

Deliberately not a job system -- that is the job runner, for jobs with tools, several steps and restart ability.
Plain chat doesn't need persistence across a process restart yet: if the server goes down during a stream, the
person's message is already stored (it is written before the run starts) -- only the unfinished reply is lost and can
be fetched again by sending once more.
"""
import asyncio
import sqlite3
import uuid
from dataclasses import dataclass, field

from assistant import threads as threads_module
from assistant.llm import LLM
from assistant.tools import registry as registry_module


@dataclass
class Run:
    id: str
    thread_id: str
    text: str = ""
    status: str = "running"  # running | done | failed
    error: str = ""
    event: asyncio.Event = field(default_factory=asyncio.Event)


class RunRegistry:
    def __init__(self, conn: sqlite3.Connection, llm: LLM):
        self.conn = conn
        self.llm = llm
        self._runs: dict[str, Run] = {}

    def start(self, thread_id: str) -> Run:
        run = Run(id=uuid.uuid4().hex[:8], thread_id=thread_id)
        self._runs[run.id] = run
        asyncio.create_task(self._execute(run))
        return run

    def get(self, run_id: str) -> Run:
        return self._runs[run_id]

    async def _execute(self, run: Run) -> None:
        try:
            history = [
                {"role": m.role, "content": m.content}
                for m in threads_module.list_messages(self.conn, run.thread_id)
            ]
            thread = threads_module.get(self.conn, run.thread_id)
            system_prompt_extra = threads_module.effective_system_prompt(self.conn, thread)
            async for delta in self.llm.reply(
                history, system_prompt_extra=system_prompt_extra, tools=registry_module.all()
            ):
                run.text += delta
                run.event.set()
            threads_module.add_message(self.conn, run.thread_id, "assistant", run.text)
            run.status = "done"
        except Exception as exc:  # noqa: BLE001 -- every error should become visible in the UI
            run.status = "failed"
            run.error = str(exc)
        run.event.set()
