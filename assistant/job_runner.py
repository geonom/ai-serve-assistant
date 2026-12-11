"""Job runner: an iterative agent loop instead of a plan fixed in advance. On
every thinking step next_step() is called with the history so far (tool calls
+ results of this job); the result is either one more tool call or "done"
(or, at the very start with an empty history, plain conversation).

A single confirmation gate per job, not per step or per file: single file
changes (new OR updated, any tool) always run at once -- CSV/Markdown files
are versioned, an undo is one click (Storage.roll_back(), route in
web/routes.py); the real risk is not data loss but that the job keeps
computing with a version that has meanwhile become wrong in the same run,
before anyone looks. The only remaining pause: if the model itself promises
MORE tools for a goal than the configured threshold (settings.py, default 5)
(required_tools), the job pauses for a short look over the plan
(status='awaiting_confirmation'), whether or not single steps write. After a
confirmation (confirmed_at set) the job runs through without asking again,
even if the promise grows later.

Both safety limits (max_steps, plan_threshold) can be changed at run time
through assistant/settings.py (UI: /settings) -- read fresh from the database
on every check, no caching, no server restart needed; a changed value applies
to jobs already running from their next step on.

question.ask is a perfectly normal but special tool: after it ran there is
nothing sensible left to do until the person answers -- so the loop treats
it like "done".

The persisted state (job + steps) survives a restart; only the asyncio.Event
for waking the SSE connection lives in process memory."""
import asyncio
import json
import sqlite3

from assistant import capabilities as capabilities_module
from assistant import grounding
from assistant import jobs as jobs_module
from assistant import settings as settings_module
from assistant import threads as threads_module
from assistant.llm import LLM, Intent
from assistant.media_client import MediaClient
from assistant.storage import Storage
from assistant.tools.audio import guess_language
from assistant.tools import registry

QUESTION_TOOL = "question.ask"
# 2000 since 2026-12-11 (500 before): two reports of five rows each did not fit, the real figures were cut off and
# the model made up its own (found in the evals, statistics_comparison).
MAX_DATA_LENGTH_IN_HISTORY = 2000


# Found live (several real campaigns): a model either repeated the same,
# already refused call, tried "done" again and again against the same unmet
# promise, OR called a tool repeatedly with the same wrong arguments and got a
# REAL tool error every time (e.g. an invalid LoRA name -> 500 from the
# gateway). In every case the refusal/error itself worked correctly each
# time, but the model never got a chance to correct itself and ran hard into
# the wall at max_steps. All three kinds are simply steps with
# status="failed" and count together as ONE stagnation series, not separately
# per tool name.


def _unsourced_note(figures: list[str], goal: object) -> str:
    """The line under an answer whose figures no tool gave, after the one extra round -- in the goal's language
    (German or English, as for speech)."""
    listed = ", ".join(figures)
    if guess_language(goal if isinstance(goal, str) else json.dumps(goal, ensure_ascii=False)) == "de":
        return f"(Hinweis: Diese Zahlen stehen in keiner gelesenen Quelle: {listed}.)"
    return f"(Note: these figures come from no source that was read: {listed}.)"


def _consecutive_refusals(steps: list[jobs_module.JobStep]) -> int:
    # Only the series directly BEFORE counts: a single successful step in
    # between resets the count.
    count = 0
    for s in reversed(steps):
        if s.status != "failed":
            break
        count += 1
    return count


MAX_MESSAGES_IN_THREAD_CONTEXT = 10
MAX_MESSAGE_LENGTH_IN_THREAD_CONTEXT = 300


def thread_file_lines(
    conn: sqlite3.Connection, thread_id: str, current_job_id: str | None = None
) -> list[str]:
    """The files earlier jobs of this chat made, as the model references them."""
    return [
        f"[file_id={a.file_id} name={a.title}]"
        for j in jobs_module.jobs_for_thread(conn, thread_id) if j.id != current_job_id
        for a in jobs_module.list_artifacts(conn, j.id)
    ]


def _thread_context_text(
    conn: sqlite3.Connection, thread_id: str, current_job_id: str | None = None
) -> str | None:
    # Found live: classifying a new message (routes.py, sending a message)
    # used to decide with a COMPLETELY EMPTY history, even on the umpteenth
    # follow-up message in a running chat -- a follow-up question about
    # pictures generated before ("describe what the pictures show") thus had
    # no chance to be recognised as a tool step (image.analyze with a real
    # file_id), and the model ended up at "conversation" -- where it has no
    # tool access at all and freely invented descriptions instead.
    # This text gives (a) the chat messages so far and (b) the files already
    # generated by EARLIER jobs of the same chat (with file_id -- the same
    # notation as in the job's own history, so the model can reference them
    # the same way). The job RUNNING RIGHT NOW is left out -- its own files
    # already come through _history_from_steps().
    messages = threads_module.list_messages(conn, thread_id)
    file_lines = thread_file_lines(conn, thread_id, current_job_id)
    if not messages and not file_lines:
        return None
    message_lines = []
    for m in messages[-MAX_MESSAGES_IN_THREAD_CONTEXT:]:
        text = m.content
        if len(text) > MAX_MESSAGE_LENGTH_IN_THREAD_CONTEXT:
            text = text[:MAX_MESSAGE_LENGTH_IN_THREAD_CONTEXT] + "…(truncated)"
        message_lines.append(f"{m.role}: {text}")
    parts = []
    if message_lines:
        parts.append("Previous messages in this chat:\n" + "\n".join(message_lines))
    if file_lines:
        parts.append(
            "Files already present from earlier jobs in this chat:\n"
            + "\n".join(file_lines)
        )
    return "\n\n".join(parts)



def _unknown_tool_message(name: str) -> str:
    """"no such tool", naming the tools the model probably meant (same name under a provider, or containing it)."""
    names = [t.name for t in registry.all()]
    near = [n for n in names if n.endswith("." + name)] or [n for n in names if name and name in n]
    hint = f" -- did you mean {', '.join(near[:5])}?" if near else ""
    return f"there is no tool named {name!r}{hint} Use a name exactly as listed in the tool catalogue."

class JobRunner:
    def __init__(
        self,
        conn: sqlite3.Connection,
        storage: Storage,
        llm: LLM,
        media: MediaClient,
        embed_model: str | None = None,
        hub=None,
    ):
        self.conn = conn
        # tools of other ai-serve plugins through the gateway's tool hub (assistant/tools/hub.py; None: only the
        # assistant's own tools) -- refreshed before each decision, so a tool the owner switches on or off counts
        # from the next step on
        self.hub = hub
        self.storage = storage
        self.llm = llm
        self.media = media
        # the knowledge index's embedding model: the media client's (ASSISTANT_EMBED_MODEL)
        self.embed_model = embed_model or getattr(media, "embed_model", None) or "bge-m3-Q8_0.gguf"
        self._events: dict[str, asyncio.Event] = {}
        # A hint the person typed in at resume(): once, only for the NEXT
        # thinking step, discarded afterwards -- no lasting job state, like
        # self._events.
        self._human_hints: dict[str, str] = {}
        # jobs cancelled while their loop runs: the loop stops before its next step
        self._cancelled: set[str] = set()
        self._background: set[asyncio.Task] = set()

    def event_for(self, job_id: str) -> asyncio.Event:
        return self._events.setdefault(job_id, asyncio.Event())

    def create(self, thread_id: str, project_id: str, goal: str) -> jobs_module.Job:
        return jobs_module.create(
            self.conn, thread_id=thread_id, project_id=project_id,
            goal_json=json.dumps(goal, ensure_ascii=False),
        )

    def start(self, job_id: str, intent: Intent | None = None) -> None:
        # If the first intent is already known (classification in the web
        # layer, to tell chat from job), the pause decision must be made
        # SYNCHRONOUSLY, before the task is even scheduled -- otherwise a status
        # query that follows right away (web route: SSE card or start button?)
        # still sees the old, unpersisted state.
        if intent is not None and intent.kind == "tool":
            job = jobs_module.get(self.conn, job_id)
            steps = jobs_module.list_steps(self.conn, job_id)
            job = self._record_required_tools(job, intent)
            if self._needs_plan_confirmation(job) and job.confirmed_at is None:
                # This branch returns without ever reaching _loop()
                # (confirm() starts the loop fresh later and picks up the
                # step persisted here).
                self._persist_proposal(job, intent, ordinal=len(steps))
                self.event_for(job_id).set()
                return
        self.event_for(job_id).set()
        asyncio.create_task(self._loop(job_id, intent))

    def _needs_plan_confirmation(self, job: jobs_module.Job) -> bool:
        required = json.loads(job.required_tools_json) if job.required_tools_json else []
        return len(required) > settings_module.get(self.conn).plan_threshold

    def _record_required_tools(self, job: jobs_module.Job, intent: Intent) -> jobs_module.Job:
        if intent.required_tools:
            job = jobs_module.add_required_tools(self.conn, job.id, intent.required_tools)
        if intent.required_counts:
            job = jobs_module.add_required_counts(self.conn, job.id, intent.required_counts)
        return job

    @staticmethod
    def _ungrounded_figures(text, goal, thread_context, steps) -> list[str]:
        """Figures in a final answer that no tool returned and the goal/conversation doesn't name."""
        sources = [goal, thread_context or ""] + [s.result_json or "" for s in steps if s.status == "done"]
        return grounding.ungrounded_figures(text, sources)

    def _missing_required_tools(
        self, job: jobs_module.Job, steps: list[jobs_module.JobStep]
    ) -> list[str]:
        if not job.required_tools_json:
            return []
        required = set(json.loads(job.required_tools_json))
        done = {s.tool for s in steps if s.status == "done"}
        return sorted(required - done)

    def _missing_counts(
        self, job: jobs_module.Job, steps: list[jobs_module.JobStep]
    ) -> list[str]:
        # Complements _missing_required_tools (a mere presence check): a goal
        # like "10 pictures" needs a COUNT check, otherwise the presence check
        # already accepts the first successful call as met (found live, see
        # required_counts in llm.py).
        #
        # The value per tool is either a plain number (the total) or a dict
        # {category: count} -- found live: a plain sum check let a lopsided
        # split (2/3/1) of a composite promise ("3 kinds of tree, 2 pictures
        # each") through unnoticed, although "2 each" was not kept. For dict
        # values only successful steps marked with the MATCHING category count.
        if not job.required_counts_json:
            return []
        required = json.loads(job.required_counts_json)
        successful = [s for s in steps if s.status == "done"]
        missing = []
        for name, value in sorted(required.items()):
            matching = [s for s in successful if s.tool == name]
            if isinstance(value, dict):
                for category, count in sorted(value.items()):
                    done = sum(1 for s in matching if s.category == category)
                    if done < count:
                        missing.append(f"{name} [{category}] ({done}/{count} done)")
            else:
                done = len(matching)
                if done < value:
                    missing.append(f"{name} ({done}/{value} done)")
        return missing

    def _plan_status_text(
        self, job: jobs_module.Job, steps: list[jobs_module.JobStep]
    ) -> str | None:
        # Proactive counterpart to the done refusal: instead of the model
        # learning about its own plan only after a refused attempt, it sees
        # BEFORE every thinking step what of its own promise is already done --
        # the same deterministic computation as at the gate, only shown
        # beforehand instead of enforced afterwards.
        if not job.required_tools_json and not job.required_counts_json:
            return None
        lines = []
        if job.required_tools_json:
            required = sorted(json.loads(job.required_tools_json))
            still_open = self._missing_required_tools(job, steps)
            done = sorted(set(required) - set(still_open))
            lines.append(
                f"Promised: {', '.join(required)}\n"
                f"Already done: {', '.join(done) or '(none of it yet)'}\n"
                f"Still open: {', '.join(still_open) or '(nothing left -- done is allowed now)'}"
            )
        open_counts = self._missing_counts(job, steps)
        if open_counts:
            lines.append(f"Promised count not reached yet: {', '.join(open_counts)}")
        return "\n".join(lines)

    def _stagnation_hint_text(self, steps: list[jobs_module.JobStep]) -> str | None:
        # Proactive counterpart to the hard pause (like _plan_status_text):
        # the model should see its own stagnation RIGHT from the first
        # refusal, not only once the threshold applies -- gives it the chance
        # to correct itself before steps are burnt. Uses the actual error
        # message of the last refusal (instead of a generic text) -- it is
        # precise enough already (names the tool concerned or the missing
        # promises) and covers both kinds of refusal without a special case.
        count = _consecutive_refusals(steps)
        if count == 0:
            return None
        return f"The last {count} calls were refused (last: {steps[-1].error})."

    def _pause_for_stagnation_if_needed(self, job_id: str, event: asyncio.Event) -> bool:
        # Shared hard pause for BOTH kinds of refusal (duplicate and done
        # refusal) -- returns True when the job was just paused (the caller
        # must return instead of carrying on with a new thinking step).
        steps = jobs_module.list_steps(self.conn, job_id)
        threshold = settings_module.get(self.conn).repeat_threshold
        if _consecutive_refusals(steps) < threshold:
            return False
        # Stagnation pause: awaiting_confirmation WITHOUT confirmed_at (that
        # specifically means "plan looked over and approved" -- a different
        # thing) and WITHOUT a "proposed" step (there is nothing confirmed to
        # run) -- tells this pause clearly apart from the plan size pause
        # without needing a new column.
        self._set_status_unless_cancelled(job_id, "awaiting_confirmation")
        event.set()
        return True

    def _is_exact_duplicate(
        self, intent: Intent, steps: list[jobs_module.JobStep]
    ) -> bool:
        new_arguments = intent.arguments or {}
        return any(
            s.status == "done" and s.tool == intent.tool
            and json.loads(s.arguments_json) == new_arguments
            for s in steps
        )

    def _persist_proposal(self, job: jobs_module.Job, intent: Intent, ordinal: int) -> None:
        jobs_module.create_step(
            self.conn, job.id, ordinal=ordinal, tool=intent.tool,
            arguments_json=json.dumps(intent.arguments or {}, ensure_ascii=False),
            status="proposed", reason=intent.reason, category=intent.category,
        )
        self._set_status_unless_cancelled(job.id, "awaiting_confirmation")

    def confirm(self, job_id: str) -> None:
        # Confirmation + resumption: the step proposed before runs first on
        # the next pass of the loop, after that the job carries on normally --
        # without asking again for further writing steps (one gate per job).
        jobs_module.set_confirmed(self.conn, job_id)
        jobs_module.set_status(self.conn, job_id, "running")
        self.event_for(job_id).set()
        asyncio.create_task(self._loop(job_id))

    def _set_status_unless_cancelled(self, job_id: str, status: str, error: str | None = None) -> None:
        # a cancel during a step or a thinking step keeps its word: nothing sets the job going again afterwards
        current = jobs_module.get(self.conn, job_id)
        if job_id in self._cancelled or (current is not None and current.status == "cancelled"):
            return
        jobs_module.set_status(self.conn, job_id, status, error=error)

    def cancel(self, job_id: str) -> bool:
        """Stop a job: a running one before its next step (the step running now finishes), a waiting one at once.
        False when it had ended already."""
        job = jobs_module.get(self.conn, job_id)
        if job is None or job.status in ("done", "failed", "cancelled"):
            return False
        self._cancelled.add(job_id)
        jobs_module.set_status(self.conn, job_id, "cancelled")
        self.event_for(job_id).set()
        if self.hub is not None:
            # its questions in ai-serve are answered no -- a later yes there must not run a cancelled job's call
            try:
                task = asyncio.get_running_loop().create_task(self.hub.decline_for_job(job_id))
                self._background.add(task)
                task.add_done_callback(self._background.discard)
            except RuntimeError:
                pass                                  # no event loop (a synchronous caller): nothing can be waiting
        return True

    def resume(self, job_id: str, hint: str = "") -> None:
        # Deliberately NOT confirm(): that would wrongly set confirmed_at
        # (which specifically means "plan looked over and approved") and switch
        # off the plan size check for the rest of the job for good. resume()
        # is the resumption after a stagnation pause -- there is no proposed
        # step to run, only a fresh thinking step with an optional human hint.
        if hint:
            self._human_hints[job_id] = hint
        jobs_module.set_status(self.conn, job_id, "running")
        self.event_for(job_id).set()
        asyncio.create_task(self._loop(job_id))

    def _history_from_steps(self, steps: list[jobs_module.JobStep]) -> list[dict]:
        history = []
        for s in steps:
            if s.status == "done":
                data = json.loads(s.result_json) if s.result_json else {}
                result_text = data.get("summary") or "(ok)"
                # Without the real file_id a follow-up step (e.g. image.edit)
                # cannot reference the generated artifact -- found live: the
                # LLM otherwise guessed the title instead of the UUID.
                artifacts = data.get("artifacts") or []
                if artifacts:
                    result_text += " " + ", ".join(
                        f'[file_id={a["file_id"]} name={a["name"]}]' for a in artifacts
                    )
                # Result.data (e.g. knowledge.search hits, table.compute
                # figures, image.analyze answers) must be visible too,
                # otherwise a follow-up step only knows the static summary
                # ("5 hits found"), never the actual content/figures.
                # Truncated, so single tools (above all knowledge.search with
                # many/long hits) don't blow up the history without limit --
                # every further thinking step gets the whole history so far
                # sent again.
                extra_data = data.get("data")
                if extra_data and extra_data != {"summary": data.get("summary")}:
                    extra_text = json.dumps(extra_data, ensure_ascii=False)
                    if len(extra_text) > MAX_DATA_LENGTH_IN_HISTORY:
                        extra_text = extra_text[:MAX_DATA_LENGTH_IN_HISTORY] + "…(truncated)"
                    result_text += " data=" + extra_text
                # The diff of an update must reach the model itself, not only
                # the web view -- otherwise it can never notice when it
                # unintentionally removed unrelated content (seen live: a
                # "correction" replaced the whole file content instead of only
                # the line meant).
                diff_lines = (data.get("update") or {}).get("diff_lines")
                if diff_lines:
                    diff_text = "\n".join(diff_lines)
                    if len(diff_text) > MAX_DATA_LENGTH_IN_HISTORY:
                        diff_text = diff_text[:MAX_DATA_LENGTH_IN_HISTORY] + "…(truncated)"
                    result_text += "\nDiff of the change:\n" + diff_text
                # Capabilities: automatic follow-up checks are useless if only
                # the web view shows them -- the model must see a PROBLEM
                # finding itself to correct it before "done", instead of it
                # only sitting nicely in the card.
                for finding in data.get("capabilities") or []:
                    status = "OK" if finding["ok"] else "PROBLEM"
                    result_text += f"\nCheck ({finding['name']}): {status} -- {finding['message']}"
            elif s.status == "failed":
                result_text = f"Error: {s.error}"
            else:
                continue
            history.append({
                "ordinal": s.ordinal,
                "tool": s.tool,
                "arguments": json.loads(s.arguments_json),
                "result": result_text,
            })
        return history

    async def _loop(self, job_id: str, intent: Intent | None = None) -> None:
        event = self.event_for(job_id)
        job = jobs_module.get(self.conn, job_id)
        goal = json.loads(job.goal_json)
        thread = threads_module.get(self.conn, job.thread_id)
        system_prompt_extra = threads_module.effective_system_prompt(self.conn, thread)
        thread_context = _thread_context_text(self.conn, job.thread_id, current_job_id=job_id)
        try:
            while True:
                if job_id in self._cancelled:
                    self._cancelled.discard(job_id)
                    event.set()
                    return
                steps = jobs_module.list_steps(self.conn, job_id)

                proposed = next((s for s in steps if s.status == "proposed"), None)
                if proposed is not None:
                    await self._run_step(job, proposed, event, goal, thread_context, steps)
                    # Successful or not: intent is already None here, the next
                    # pass fetches a fresh thinking step either way -- the
                    # failed step (if one came about) is then already part of
                    # the history it sees.
                    continue

                if intent is None:
                    max_steps = settings_module.get(self.conn).max_steps
                    if len(steps) >= max_steps:
                        raise RuntimeError(f"Safety limit reached ({max_steps} steps)")
                    history = self._history_from_steps(steps)
                    plan_status = self._plan_status_text(job, steps)
                    stagnation_hint = self._stagnation_hint_text(steps)
                    human_hint = self._human_hints.pop(job_id, None)
                    if human_hint:
                        stagnation_hint = (
                            f"{stagnation_hint or ''} Hint from the user: {human_hint}"
                        ).strip()
                    if self.hub is not None:
                        await self.hub.refresh()
                    try:
                        intent = await self.llm.next_step(
                            goal, registry.all(), history,
                            plan_status=plan_status, stagnation_hint=stagnation_hint,
                            system_prompt_extra=system_prompt_extra, thread_context=thread_context,
                        )
                    except Exception as exc:  # noqa: BLE001 -- like tool errors: visible
                        # instead of a silent job abort. Found live: a 422 from the gateway
                        # (the model returned no JSON matching the schema) used to run
                        # UNCAUGHT into the outer handler and ended the WHOLE job at once --
                        # without a visible step, without a chance of stagnation recovery/
                        # retry, unlike real tool errors (_run_step).
                        step = jobs_module.create_step(
                            self.conn, job_id, ordinal=len(steps),
                            tool="system.decision_failed", arguments_json="{}",
                        )
                        jobs_module.set_step_status(
                            self.conn, step.id, "failed", error=str(exc)
                        )
                        event.set()
                        if self._pause_for_stagnation_if_needed(job_id, event):
                            return
                        continue
                if job_id in self._cancelled:
                    # cancelled while the model was thinking: nothing it decided runs (found live 2026-12-11)
                    self._cancelled.discard(job_id)
                    event.set()
                    return
                job = self._record_required_tools(job, intent)

                if intent.kind in ("done", "conversation"):
                    if intent.kind == "done":
                        # The LLM doesn't decide itself whether a goal is really
                        # reached -- the loop checks it deterministically
                        # against its own promise ("grounded in reality, not
                        # what it wanted to happen"). A refused report becomes
                        # visible as a real failed step, no silent bounce.
                        missing = self._missing_required_tools(job, steps)
                        missing_counts = self._missing_counts(job, steps)
                        if missing or missing_counts:
                            error_parts = []
                            if missing:
                                error_parts.append(
                                    "promised but not yet run tools: "
                                    + ", ".join(missing)
                                )
                            if missing_counts:
                                error_parts.append(
                                    "promised count not reached yet: "
                                    + ", ".join(missing_counts)
                                )
                            step = jobs_module.create_step(
                                self.conn, job_id, ordinal=len(steps),
                                tool="system.done_refused", arguments_json="{}",
                            )
                            jobs_module.set_step_status(
                                self.conn, step.id, "failed",
                                error="'done' refused -- " + "; ".join(error_parts),
                            )
                            event.set()
                            if self._pause_for_stagnation_if_needed(job_id, event):
                                return
                            intent = None
                            continue
                    text = intent.summary or intent.reason or "Done."
                    if intent.kind == "done":
                        figures = self._ungrounded_figures(text, goal, thread_context, steps)
                        if figures and any(s.tool == "system.answer_check" for s in steps):
                            # asked once already: the answer stands, but says which figures no source gave
                            text = text.rstrip() + "\n\n" + _unsourced_note(figures, goal)
                        elif figures:
                            # Found live 2026-12-11: an answer naming its source carried a year and a height that
                            # no tool had returned. Asked once more; the second answer stands (assistant/grounding.py).
                            step = jobs_module.create_step(
                                self.conn, job_id, ordinal=len(steps),
                                tool="system.answer_check", arguments_json="{}",
                            )
                            jobs_module.set_step_status(
                                self.conn, step.id, "failed",
                                error=("'done' asked once more -- these figures in the answer appear in no tool "
                                       "result and not in the goal: " + ", ".join(figures) + ". Take them from a "
                                       "source (read the page or file that states them), compute them with a tool, "
                                       "or leave them out and say what you could not find. If one is your own "
                                       "estimate, say so in the answer."),
                            )
                            event.set()
                            intent = None
                            continue
                    threads_module.add_message(
                        self.conn, job.thread_id, role="assistant", content=text
                    )
                    self._set_status_unless_cancelled(job_id, "done")
                    break

                ordinal = len(steps)

                if self._is_exact_duplicate(intent, steps):
                    # Found live: after a done refusal the LLM sometimes repeated
                    # the same, already successful call with BYTE-IDENTICAL
                    # arguments instead of a still missing tool -- once up to
                    # the safety limit. Unlike "the same tool with different
                    # arguments" (e.g. several pictures), an exact duplicate is
                    # always redundant -- except an action that adds something (a
                    # slide, a row): found live 2026-12-11, "add a slide" twice with
                    # {} was refused three times; the refusal now says to tell such
                    # calls apart by an argument (the position).
                    #
                    # Found live: the refusal used to ALWAYS suggest "maybe
                    # something is still missing", even when according to
                    # _missing_required_tools()/_missing_counts() everything
                    # was already met -- this contradictory message, repeated
                    # with repeated duplicates, probably drowned out the
                    # information that was already correct elsewhere
                    # (_plan_status_text()).
                    missing = self._missing_required_tools(job, steps)
                    missing_counts = self._missing_counts(job, steps)
                    if missing or missing_counts:
                        error_text = (
                            f"Tool call refused -- '{intent.tool}' was already run successfully "
                            "with identical arguments. Call a still missing tool instead, or "
                            "the same tool with different arguments if another call is "
                            "really needed -- e.g. one more slide or row: pass an argument "
                            "that tells the calls apart, such as its position (index)."
                        )
                    else:
                        error_text = (
                            f"Tool call refused -- '{intent.tool}' was already run successfully "
                            "with identical arguments. All promised tools and counts are "
                            "already met -- there is nothing left to do. Answer in the next "
                            'step with kind="done".'
                        )
                    step = jobs_module.create_step(
                        self.conn, job_id, ordinal=ordinal,
                        tool="system.duplicate_refused", arguments_json="{}",
                    )
                    jobs_module.set_step_status(self.conn, step.id, "failed", error=error_text)
                    event.set()
                    if self._pause_for_stagnation_if_needed(job_id, event):
                        return
                    intent = None
                    continue

                if self._needs_plan_confirmation(job) and job.confirmed_at is None:
                    self._persist_proposal(job, intent, ordinal)
                    event.set()
                    return

                step = jobs_module.create_step(
                    self.conn, job_id, ordinal=ordinal, tool=intent.tool,
                    arguments_json=json.dumps(intent.arguments or {}, ensure_ascii=False),
                    reason=intent.reason, category=intent.category,
                )
                intent = None
                successful = await self._run_step(job, step, event, goal, thread_context, steps)
                if not successful:
                    if self._pause_for_stagnation_if_needed(job_id, event):
                        return
                    continue

                if step.tool == QUESTION_TOOL:
                    new_steps = jobs_module.list_steps(self.conn, job_id)
                    data = json.loads(new_steps[-1].result_json or "{}")
                    question = data.get("summary") or "?"
                    threads_module.add_message(
                        self.conn, job.thread_id, role="assistant", content=question
                    )
                    self._set_status_unless_cancelled(job_id, "done")
                    return
        except Exception as exc:  # noqa: BLE001 -- every error must become visible in the UI
            error_text = str(exc)
            for running in jobs_module.list_steps(self.conn, job_id):
                if running.status == "running":
                    jobs_module.set_step_status(self.conn, running.id, "failed", error=error_text)
            self._set_status_unless_cancelled(job_id, "failed", error=error_text)
        event.set()

    async def _run_step(
        self, job: jobs_module.Job, step: jobs_module.JobStep, event: asyncio.Event,
        goal: str, thread_context: str | None, steps: list[jobs_module.JobStep],
    ) -> bool:
        jobs_module.set_step_status(self.conn, step.id, "running")
        event.set()

        try:
            definition = registry.get(step.tool)
        except KeyError:
            # Found live (2026-12-11): "run_python" for the hub's "code.run_python" ended the whole job. A failed
            # step the model can read and correct, like any tool error.
            jobs_module.set_step_status(self.conn, step.id, "failed", error=_unknown_tool_message(step.tool))
            event.set()
            return False
        arguments = json.loads(step.arguments_json)

        # Remember the version BEFORE running, in case this is an update --
        # makes the later diff in the web layer exact per step (version N vs.
        # N+1 for EXACTLY this step), even when the same file is updated
        # several times in the same job.
        update_file_id = arguments.get("update_file_id")
        previous_version = None
        if update_file_id:
            try:
                previous_version = self.storage.get_file(update_file_id).current_version
            except KeyError:
                pass  # invalid id -- the call itself reports that cleanly in a moment

        # Only finished steps -- the `step` running right now is "running" at
        # this point, not "done", so it correctly doesn't appear yet in its own
        # previous results.
        previous_results = [
            {
                "ordinal": s.ordinal, "tool": s.tool,
                "data": json.loads(s.result_json or "{}").get("data"),
            }
            for s in steps if s.status == "done"
        ]
        ctx = registry.Context(
            storage=self.storage,
            project_id=job.project_id,
            media=self.media,
            conn=self.conn,
            embed_model=self.embed_model,
            progress=lambda _text: event.set(),
            llm=self.llm,
            goal=goal,
            thread_context=thread_context,
            previous_results=previous_results,
            job_id=job.id,
        )
        try:
            if asyncio.iscoroutinefunction(definition.function):
                # GPU/network tools (TTS, STT, ComfyUI) -- run as a real asyncio
                # coroutine and don't block the event loop while waiting for
                # the GPU.
                result = await definition.function(ctx, **arguments)
            else:
                # Local, fast tools (charts, Mermaid). Deliberately synchronous
                # instead of asyncio.to_thread: they use the same
                # sqlite3.Connection as the rest of the app, and that is not
                # thread-safe (check_same_thread). With millisecond run times
                # and no GPU call a short block of the event loop is harmless --
                # only real CPU load (PDF/OCR) would call for a worker of its own.
                result = definition.function(ctx, **arguments)
        except Exception as exc:  # noqa: BLE001 -- a tool error is a real, showable fact
            # Found live: a wrongly formatted argument or an unsupported file
            # type used to end the WHOLE job at once -- the model never got to
            # see the cause and could never correct itself, although the error
            # was often trivial to fix (e.g. a wrong operations format). Same
            # principle as the refusals (done/duplicate): a real, visible
            # failed step instead of a silent abort -- the model may react,
            # max_steps stays the safety net for cases it really can't solve
            # by itself.
            jobs_module.set_step_status(self.conn, step.id, "failed", error=str(exc))
            event.set()
            return False

        for file in result.artifacts:
            jobs_module.add_artifact(
                self.conn, job.id, file_id=file.id, kind=step.tool, title=file.name
            )
        result_data = {
            "summary": result.summary,
            "data": result.data,
            "artifacts": [{"file_id": f.id, "name": f.name} for f in result.artifacts],
        }
        if previous_version is not None:
            result_data["update"] = {
                "file_id": update_file_id, "previous_version": previous_version,
                "diff_lines": self.storage.text_diff(
                    update_file_id, previous_version, previous_version + 1
                ),
            }
        # Capabilities: automatic follow-up checks, no LLM decision -- trigger
        # matches against the actual result (e.g. an artifact's mime), not
        # against the tool name.
        matching_capabilities = capabilities_module.matching(step, result)
        if matching_capabilities:
            result_data["capabilities"] = [
                {"name": c.name, "ok": finding.ok, "message": finding.message}
                for c in matching_capabilities for finding in [c.function(ctx, result)]
            ]
        jobs_module.set_step_status(
            self.conn, step.id, "done",
            result_json=json.dumps(result_data, ensure_ascii=False),
        )
        event.set()
        return True
