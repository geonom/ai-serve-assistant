import asyncio
import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse, Response, StreamingResponse

from assistant import activity as activity_module
from assistant import deletion_log as deletion_log_module
from assistant import jobs as jobs_module
from assistant import projects as projects_module
from assistant import settings as settings_module
from assistant import tasks as tasks_module
from assistant import threads as threads_module
from assistant import voice_cases as voice_cases_module
from assistant import voice_scripts as voice_scripts_module
from assistant import users as users_module
from assistant.job_runner import _consecutive_refusals, _thread_context_text, thread_file_lines
from assistant.knowledge import index as index_module
from assistant.storage import FileConflict
from assistant.tools import registry
from assistant.users import User
from assistant.web.auth import (
    current_user, reload_sidebar_projects, require_admin, require_membership, require_owner,
)
from assistant.web.i18n import COOKIE as LANG_COOKIE, SUPPORTED as LANGUAGES, language_for, translate
from assistant.web.sse import sse_event

router = APIRouter()


def _sidebar_data(conn, storage, project_id: str) -> dict:
    # For fragments/project_sidebar.html, which base.html includes (a Jinja include shares the calling page's context
    # automatically) -- own variable names instead of "files"/"threads", because some routes (e.g. trash.html)
    # already use those names for OTHER data (archived instead of active files/threads).
    return {
        "sidebar_files": storage.files_for_project(project_id),
        "sidebar_conversations": threads_module.list_for_project(conn, project_id),
        "sidebar_tasks": tasks_module.for_project(conn, project_id),
    }


def _base_template(request: Request) -> str:
    # htmx sets HX-Request on every htmx.ajax() call automatically -- curl/tests without this header still get the
    # full page with icon rail/sidebar, a click from the running app (opening a tab) only the content itself, which
    # tabs.js puts into a tab pane.
    return "tab_empty.html" if request.headers.get("HX-Request") == "true" else "base.html"


def _context_list_response(request: Request, project, context: str, conn, storage, new_tab: dict | None = None):
    # Sidebar forms (upload, create/complete/delete a task, new conversation, file to the trash) run via htmx against
    # their own .context-list instead of reloading the whole page -- a full reload would close every open tab and
    # e.g. stop an audio preview that is playing (found live). Without HX-Request (curl/tests/no JS) the caller stays
    # responsible for redirecting.
    # new_tab: before the switch to htmx, "New conversation" opened the new thread automatically through a full
    # redirect -- tabs.js reads the data-new-tab-* attributes on the root element to do that on the client instead.
    # oob_badges: the counters in the segment tabs live outside the swapped .context-list -- without this
    # out-of-band swap they would stay at the state of the last full page load after every change (found live:
    # "Conversations 1" despite two entries).
    templates = request.app.state.templates
    return templates.TemplateResponse(
        request, f"fragments/context_list_{context}.html",
        {
            "project": project, "start_context": context, "new_tab": new_tab, "oob_badges": True,
            **_sidebar_data(conn, storage, project.id),
        },
    )


def _location_parts(location: dict) -> tuple[str, dict]:
    # (English text with placeholders, values) -- the job card translates it in the page's language (t(label, **vars)).
    if "page" in location:
        return "Page {n}", {"n": location["page"]}
    if "paragraph" in location:
        return "Paragraph {n}", {"n": location["paragraph"]}
    if "slide" in location:
        return "Slide {n}", {"n": location["slide"]}
    if "chapter" in location:
        return "Chapter {n}", {"n": location["chapter"]}
    if "transcript" in location:
        return "Transcript", {}
    return ", ".join(f"{k}: {v}" for k, v in location.items()), {}


def _location_text(location: dict, lang: str = "en") -> str:
    label, values = _location_parts(location)
    return translate(label, lang, **values)


def _update_diffs(storage, steps: list[jobs_module.JobStep]) -> list[dict]:
    # A diff afterwards instead of a preview beforehand -- an update runs at once (no confirmation gate), so the
    # diff is built from the two REAL, already stored versions (previous_version was recorded by the job runner
    # before the tool ran -- this makes the diff exact per step, even when the same file is updated several times in
    # the same job).
    diffs = []
    for s in steps:
        if s.status != "done" or not s.result_json:
            continue
        info = json.loads(s.result_json).get("update")
        if not info:
            continue
        try:
            file = storage.get_file(info["file_id"])
        except KeyError:
            continue  # file deleted since / no longer found -- no crash
        old_version = info["previous_version"]
        new_version = old_version + 1
        entry = {
            "file_name": file.name, "file_id": info["file_id"],
            "old_version": old_version, "new_version": new_version,
        }
        lines = storage.text_diff(info["file_id"], old_version, new_version)
        if lines is not None:
            entry["type"] = "text"
            entry["lines"] = lines
        elif (file.mime or "").startswith("image/"):
            # No text diff possible, but an image -- show the old and the new image side by side instead of a raw
            # byte comparison.
            entry["type"] = "image"
        else:
            # PDF/audio/video: neither text nor image -- a plain version note with a download link to the old
            # version, no visual comparison (a deliberate limit).
            entry["type"] = "binary"
        diffs.append(entry)
    return diffs


# The labels are English source text -- job_card_content.html translates them (t(e.display_name) for system steps).
# UX finding: the full step list of multi-step jobs quickly grows beyond a whole screen and dominates the chat
# thread. By default the card shows only a compact summary (see job_card_content.html) -- the full reasons/error
# texts stay reachable behind a <details> toggle instead of disappearing.
_SYSTEM_STEP_LABELS = {
    "system.duplicate_refused": "Repetition detected and refused",
    "system.done_refused": "“Done” refused (promise not yet kept)",
    "system.decision_failed": "Decision failed",
}


def _steps_display(steps: list[jobs_module.JobStep]) -> list[dict]:
    # after_error marks the first REAL tool step after a failure -- that is the visible "the model reacted" moment.
    # System markers themselves (duplicate_refused & co., always status="failed" too) deliberately do NOT get the
    # mark, otherwise a whole stagnation chain of refusals would each be marked as a "retry" instead of only the one
    # real restart after it.
    enriched = []
    previous_failed = False
    for s in steps:
        is_system = s.tool.startswith("system.")
        enriched.append({
            "step": s,
            "is_system": is_system,
            "after_error": previous_failed and not is_system,
            "display_name": _SYSTEM_STEP_LABELS.get(s.tool, s.tool) if is_system else s.tool,
        })
        previous_failed = s.status == "failed"
    return enriched


def _checks_from_steps(steps: list[jobs_module.JobStep]) -> list[dict]:
    # Capabilities: automatic follow-up checks -- purely informational in the card, the actual feedback to the model
    # runs over the same history channel as diffs (job_runner.py).
    checks = []
    for s in steps:
        if s.status != "done" or not s.result_json:
            continue
        findings = json.loads(s.result_json).get("capabilities")
        if findings:
            checks.extend(findings)
    return checks


def _job_card_context(conn, storage, job: jobs_module.Job) -> dict:
    from assistant.tools import hub as hub_module
    goal = json.loads(job.goal_json)
    steps = jobs_module.list_steps(conn, job.id)
    artifacts = []
    for a in jobs_module.list_artifacts(conn, job.id):
        file = storage.get_file(a.file_id)
        entry = {
            "title": a.title, "file_id": a.file_id, "mime": file.mime, "mermaid_code": None,
            "current_version": file.current_version,
        }
        if file.mime == "text/vnd.mermaid":
            entry["mermaid_code"] = storage.read_content(a.file_id).decode("utf-8")
        artifacts.append(entry)

    # Every tool can fill Result.data (not only file artifacts, see tools/registry.py) -- hits/answer are known
    # shapes rendered on their own; everything else falls back to a generic JSON view, so that no tool result stays
    # silently invisible (exactly that happened to image.analyze and table.compute at first). Runs over ALL steps
    # finished so far, not only once the whole job is done -- results should appear live as soon as a single step
    # is done.
    search_hits = []
    answers = []
    other_data = []
    for s in steps:
        if not s.result_json:
            continue
        data = json.loads(s.result_json).get("data")
        if not data:
            continue
        # Not every tool returns a dict -- table.compare's pairs mode returns a LIST of comparison results. The three
        # known shapes rendered on their own (hits/question/answer) are all dict-specific; everything else (lists
        # included) falls back to the generic JSON view, so that no tool result stays silently invisible.
        if isinstance(data, dict) and data.get("hits") is not None:
            for h in data["hits"]:
                label, values = _location_parts(h["location"])
                search_hits.append({
                    **h, "location_text": _location_text(h["location"]),
                    "location_label": label, "location_vars": values,
                })
        elif isinstance(data, dict) and "question" in data:
            # question.ask: visible live right in the card, not only after a reload through the chat entry that is
            # stored separately.
            answers.append(data["question"])
        elif isinstance(data, dict) and "answer" in data:
            answers.append(data["answer"])
        else:
            other_data.append(json.dumps(data, indent=2, ensure_ascii=False))

    planned_tools = (
        sorted(json.loads(job.required_tools_json)) if job.required_tools_json else []
    )
    # A rough remainder, not "the next steps" -- the loop doesn't plan ahead, so there is no real order. Only shows
    # which promised tools have NOT been a successful step yet.
    done_tools = {s.tool for s in steps if s.status == "done"}
    pending_tools = sorted(set(planned_tools) - done_tools)

    # awaiting_confirmation means either "check the plan before the start" (a "proposed" step waits to be run) OR
    # "stagnation detected" (nothing waits, the job is stuck on the same repetition) -- told apart only by whether a
    # proposed step exists, no new column needed.
    stagnation = None
    if job.status == "awaiting_confirmation" and not any(s.status == "proposed" for s in steps):
        stagnation = {
            "count": _consecutive_refusals(steps),
            "last_error": steps[-1].error if steps else None,
        }

    return {
        "job": job,
        "goal": goal,
        "steps": steps,
        "steps_display": _steps_display(steps),
        "artifacts": artifacts,
        "search_hits": search_hits,
        "answers": answers,
        "other_data": other_data,
        "planned_tools": planned_tools,
        "pending_tools": pending_tools,
        "updates": _update_diffs(storage, steps),
        "checks": _checks_from_steps(steps),
        "stagnation": stagnation,
        "tool_questions": [
            {**q, "arguments_text": json.dumps(q["arguments"], ensure_ascii=False, indent=1)[:600]}
            for q in hub_module.pending_for_job(job.id)
        ],
    }


def _admin_dashboard_modules() -> list[users_module.DashboardModule]:
    return [
        users_module.DashboardModule(module=m, visible=True, position=i)
        for i, m in enumerate(users_module.DASHBOARD_MODULES)
    ]


@router.get("/")
async def start(request: Request, user: User = Depends(current_user)):
    conn = request.app.state.conn
    templates = request.app.state.templates

    # First visit (only real users -- admins have no onboarding, see the User.onboarding_seen_at comment).
    if not user.is_admin and user.onboarding_seen_at is None:
        own_projects = users_module.projects_for_user(conn, user.id)
        personal_project = next((p for p in own_projects if p.kind == "personal"), None)
        return templates.TemplateResponse(
            request, "onboarding.html",
            {"user": user, "personal_project": personal_project},
        )

    # Admins see every project -- a regular user only their own memberships.
    projects = (
        projects_module.all(conn) if user.is_admin
        else users_module.projects_for_user(conn, user.id)
    )
    modules = (
        users_module.get_dashboard_settings(conn, user.id) if not user.is_admin
        else _admin_dashboard_modules()
    )
    activities = activity_module.for_projects(conn, [p.id for p in projects])
    open_tasks = tasks_module.open_for_projects(conn, [p.id for p in projects])
    project_names = {p.id: p.name for p in projects}
    return templates.TemplateResponse(
        request, "start.html",
        {
            "projects": projects, "modules": modules, "activities": activities,
            "tasks": open_tasks, "project_names": project_names,
            "base_template": _base_template(request),
        },
    )


@router.post("/onboarding/done")
async def onboarding_done(request: Request, user: User = Depends(current_user)):
    conn = request.app.state.conn
    if not user.is_admin:
        users_module.finish_onboarding(conn, user.id)
    return RedirectResponse(url="/", status_code=303)


def _read_dashboard_modules(conn, user: User):
    return (
        users_module.get_dashboard_settings(conn, user.id) if not user.is_admin
        else _admin_dashboard_modules()
    )


@router.get("/dashboard/settings")
async def dashboard_settings_view(request: Request, user: User = Depends(current_user)):
    conn = request.app.state.conn
    templates = request.app.state.templates
    modules = _read_dashboard_modules(conn, user)
    return templates.TemplateResponse(
        request, "dashboard_settings.html",
        {"modules": modules, "base_template": _base_template(request)},
    )


@router.post("/dashboard/settings")
async def dashboard_settings_save(request: Request, user: User = Depends(current_user)):
    # Only the visibility -- the order runs through the up/down route below (UX finding: a free number field per
    # module was confusing, see move_dashboard_module).
    conn = request.app.state.conn
    form = await request.form()
    if not user.is_admin:
        current = users_module.get_dashboard_settings(conn, user.id)
        new = [
            users_module.DashboardModule(
                module=m.module, visible=f"visible_{m.module}" in form, position=m.position,
            )
            for m in current
        ]
        users_module.set_dashboard_settings(conn, user.id, new)
    if request.headers.get("HX-Request") == "true":
        # Render directly instead of redirecting to "/" -- a redirect to "/" would be doubly wrong here: "/" is
        # dual-mode itself and would render the dashboard *content* into the overlay while the person is editing the
        # dashboard *settings*.
        templates = request.app.state.templates
        modules = _read_dashboard_modules(conn, user)
        return templates.TemplateResponse(
            request, "dashboard_settings.html",
            {"modules": modules, "base_template": _base_template(request)},
        )
    return RedirectResponse(url="/", status_code=303)


@router.post("/dashboard/settings/{module}/move")
async def dashboard_module_move(
    request: Request, module: str, direction: str = Form(...), user: User = Depends(current_user),
):
    conn = request.app.state.conn
    if not user.is_admin:
        users_module.move_dashboard_module(conn, user.id, module, direction=direction)
    if request.headers.get("HX-Request") == "true":
        templates = request.app.state.templates
        modules = _read_dashboard_modules(conn, user)
        return templates.TemplateResponse(
            request, "dashboard_settings.html",
            {"modules": modules, "base_template": _base_template(request)},
        )
    return RedirectResponse(url="/dashboard/settings", status_code=303)


# --- Spoken test cases (assistant/voice_cases.py): recorded on this page, kept on this computer only ---------------

VOICE_LANGUAGE_LABELS = {"de": "German", "en": "English", "mixed": "Mixed"}

VOICE_KIND_LABELS = {
    "chat": "Small talk or a question",
    "job": "A job (needs a tool)",
    "followup": "A follow-up",
    "interrupt": "An interruption",
    "other": "Something else",
}


def _owner_only(user: User) -> None:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Only the owner records test cases")


def _voice_list(request: Request):
    return request.app.state.templates.TemplateResponse(
        request, "fragments/voice_case_list.html",
        {"cases": list(reversed(request.app.state.voice_cases.all())), "kind_labels": VOICE_KIND_LABELS,
         "language_labels": VOICE_LANGUAGE_LABELS},
    )


@router.get("/voice-cases")
async def voice_cases_page(request: Request, user: User = Depends(current_user), after: str = "", free: int = 0):
    _owner_only(user)
    store = request.app.state.voice_cases
    script = None if free else store.next_script(after or None)
    done = len({c.script_id for c in store.all() if c.script_id})
    return request.app.state.templates.TemplateResponse(
        request, "voice_cases.html",
        {"cases": list(reversed(store.all())), "kind_labels": VOICE_KIND_LABELS,
         "language_labels": VOICE_LANGUAGE_LABELS, "base_template": _base_template(request), "user": user,
         "script": script, "free": bool(free), "scripts_done": done,
         "scripts_total": len(voice_scripts_module.SCRIPTS)},
    )


@router.post("/voice-cases/transcribe")
async def voice_cases_transcribe(
    request: Request, audio: UploadFile = File(...), user: User = Depends(current_user),
):
    _owner_only(user)
    data = await audio.read(voice_cases_module.MAX_AUDIO_BYTES + 1)
    try:
        voice_cases_module.audio_extension(audio.content_type)
        if len(data) > voice_cases_module.MAX_AUDIO_BYTES:
            raise voice_cases_module.Refused("the recording is larger than 20 MB")
    except voice_cases_module.Refused as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        text = await request.app.state.media.transcribe(data)
    except Exception as exc:  # noqa: BLE001 -- the page then lets the owner type it
        raise HTTPException(status_code=502, detail=f"Transcribing failed: {exc}")
    return {"text": text.strip()}


@router.post("/voice-cases")
async def voice_cases_add(
    request: Request, audio: UploadFile = File(...), kind: str = Form(...), said: str = Form(""),
    expected: str = Form(""), language: str = Form("de"), script_id: str = Form(""), heard: str = Form(""),
    user: User = Depends(current_user),
):
    _owner_only(user)
    data = await audio.read(voice_cases_module.MAX_AUDIO_BYTES + 1)
    try:
        request.app.state.voice_cases.add(data, audio.content_type, kind, said=said, expected=expected,
                                          language=language, script_id=script_id, heard=heard)
    except voice_cases_module.Refused as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _voice_list(request)


@router.get("/voice-cases/{case_id}/audio")
async def voice_cases_audio(request: Request, case_id: str, user: User = Depends(current_user)):
    _owner_only(user)
    store = request.app.state.voice_cases
    case = store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Recording not found")
    ext = case.file.rsplit(".", 1)[-1]
    mime = next(m for m, e in voice_cases_module.AUDIO_TYPES.items() if e == ext)
    return Response(content=store.audio_path(case).read_bytes(), media_type=mime)


@router.post("/voice-cases/{case_id}/delete")
async def voice_cases_delete(request: Request, case_id: str, user: User = Depends(current_user)):
    _owner_only(user)
    if not request.app.state.voice_cases.delete(case_id):
        raise HTTPException(status_code=404, detail="Recording not found")
    return _voice_list(request)


@router.get("/settings")
async def settings_view(request: Request, user: User = Depends(current_user)):
    conn = request.app.state.conn
    templates = request.app.state.templates
    return templates.TemplateResponse(
        request, "settings.html",
        {
            "settings": settings_module.get(conn), "user": user,
            "base_template": _base_template(request),
        },
    )


@router.post("/settings/display-name")
async def display_name_save(
    request: Request, display_name: str = Form(...), user: User = Depends(current_user),
):
    # UX finding: at first setup the display name is only guessed from the login (see
    # users.display_name_from_login) -- here the person can correct it themselves if the guess is off.
    conn = request.app.state.conn
    if not user.is_admin and display_name.strip():
        # Take the return value, don't keep using the old `user` object -- the dependency loaded it BEFORE this
        # update and it would otherwise still carry the old display name into the HX answer below.
        user = users_module.set_display_name(conn, user.id, display_name.strip())
    if request.headers.get("HX-Request") == "true":
        # Render directly instead of following a redirect -- avoids any question of whether htmx follows the 303 and
        # what the target route then returns; exactly the same pattern as settings_save() below, which never
        # redirected.
        templates = request.app.state.templates
        return templates.TemplateResponse(
            request, "settings.html",
            {
                "settings": settings_module.get(conn), "user": user,
                "base_template": _base_template(request),
            },
        )
    return RedirectResponse(url="/settings", status_code=303)


@router.post("/settings/language")
async def language_save(request: Request, lang: str = Form(""), user: User = Depends(current_user)):
    # Per browser, a cookie -- "" (or anything unknown) removes the choice, then the browser's language decides again.
    # htmx: HX-Refresh reloads the whole page, so the icon rail, sidebar and open tabs change language too.
    if request.headers.get("HX-Request") == "true":
        response = Response(status_code=200, headers={"HX-Refresh": "true"})
    else:
        response = RedirectResponse(url="/settings", status_code=303)
    if lang in LANGUAGES:
        response.set_cookie(LANG_COOKIE, lang, max_age=365 * 24 * 3600, samesite="lax", httponly=True)
    else:
        response.delete_cookie(LANG_COOKIE)
    return response


@router.post("/settings")
async def settings_save(
    request: Request,
    max_steps: int = Form(...),
    plan_threshold: int = Form(...),
    repeat_threshold: int = Form(...),
    system_prompt: str = Form(""),
    user: User = Depends(current_user),
):
    # The form POST is the "API" at the same time -- this app has no JSON endpoints otherwise, every change runs
    # through the same form-encoded POST (e.g. /projects), callable from curl/scripts without a special case.
    conn = request.app.state.conn
    templates = request.app.state.templates
    base_template = _base_template(request)
    try:
        current = settings_module.update(
            conn,
            max_steps=max_steps,
            plan_threshold=plan_threshold,
            repeat_threshold=repeat_threshold,
            system_prompt=system_prompt,
        )
    except ValueError as exc:
        attempted = settings_module.Settings(
            max_steps=max_steps,
            plan_threshold=plan_threshold,
            repeat_threshold=repeat_threshold,
            system_prompt=system_prompt,
        )
        # By default htmx does NOT swap on 4xx (a deliberate global default, see e.g. the silent 404 for a stale
        # project icon link) -- an HX-Request sender would not see the error message with status 400 at all. So only
        # the HX branch falls back to 200; the regular form POST (curl/tests without HX-Request) stays at 400.
        status_code = 200 if request.headers.get("HX-Request") == "true" else 400
        return templates.TemplateResponse(
            request, "settings.html",
            {"settings": attempted, "error": translate(str(exc), language_for(request)), "base_template": base_template},
            status_code=status_code,
        )
    return templates.TemplateResponse(
        request, "settings.html", {"settings": current, "base_template": base_template},
    )


@router.post("/projects")
async def project_create(
    request: Request, name: str = Form(...), kind: str = Form("personal"),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    p = projects_module.create(conn, name=name, kind=kind)
    # Admins need no membership row -- they see everything through the bypass (user.is_admin), and there is no real
    # users row for them that project_members could point to.
    if not user.is_admin:
        users_module.add_member(conn, p.id, user.id, role="owner")
    if request.headers.get("HX-Request") == "true":
        # The "New project" form lives in the dashboard overlay -- creating behaves like a click on a project icon:
        # the sidebar shows the new project, the same answer shape as project_view()'s HX branch (including the OOB
        # icon rail), which closes the overlay through the same existing #project-sidebar-area afterSwap branch in
        # tabs.js. Reload request.state.sidebar_projects -- the dependency took the snapshot BEFORE this create(),
        # the new project would otherwise be missing from the OOB answer.
        reload_sidebar_projects(request, conn, user)
        storage = request.app.state.storage
        templates = request.app.state.templates
        return templates.TemplateResponse(
            request, "fragments/project_sidebar_swap.html",
            {
                "project": p, "is_owner": True, "active_project_id": p.id,
                **_sidebar_data(conn, storage, p.id),
            },
        )
    return RedirectResponse(url=f"/projects/{p.id}", status_code=303)


@router.get("/projects/{project_id}")
async def project_view(request: Request, project_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    is_owner = user.is_admin or users_module.is_owner(conn, user.id, project_id)

    if request.headers.get("HX-Request") == "true":
        # The icon rail clicks hx-get against #project-sidebar-area -- only the sidebar is swapped (plus the icon
        # rail out of band), the tab area stays untouched. Open tabs/SSE/audio in EVERY project survive a project
        # switch.
        return templates.TemplateResponse(
            request, "fragments/project_sidebar_swap.html",
            {
                "project": p, "is_owner": is_owner, "active_project_id": p.id,
                **_sidebar_data(conn, storage, project_id),
            },
        )

    return templates.TemplateResponse(
        request, "project.html",
        {
            "project": p, "is_owner": is_owner, "tab": "files",
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.get("/projects/{project_id}/tasks")
async def project_tasks_view(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    tasks = tasks_module.for_project(conn, project_id)
    is_owner = user.is_admin or users_module.is_owner(conn, user.id, project_id)
    return templates.TemplateResponse(
        request, "project_tasks.html",
        {
            "project": p, "tasks": tasks, "is_owner": is_owner, "tab": "tasks",
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.get("/projects/{project_id}/conversations")
async def project_conversations_view(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    thread_list = threads_module.list_for_project(conn, project_id)
    is_owner = user.is_admin or users_module.is_owner(conn, user.id, project_id)
    return templates.TemplateResponse(
        request, "project_conversations.html",
        {
            "project": p, "threads": thread_list, "is_owner": is_owner, "tab": "conversations",
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.get("/projects/{project_id}/description")
async def project_description_view(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    is_owner = user.is_admin or users_module.is_owner(conn, user.id, project_id)
    return templates.TemplateResponse(
        request, "project_description.html",
        {
            "project": p, "is_owner": is_owner, "tab": "description",
            "base_template": _base_template(request),
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.post("/projects/{project_id}/description")
async def project_description_save(
    request: Request, project_id: str, description: str = Form(""),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    p = projects_module.set_description(conn, project_id, description)
    return templates.TemplateResponse(
        request, "project_description.html",
        {
            "project": p, "is_owner": True, "tab": "description",
            "base_template": _base_template(request),
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.post("/projects/{project_id}/color")
async def project_color_save(
    request: Request, project_id: str, color: str = Form(""), reset: str = Form(""),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    p = projects_module.set_color(conn, project_id, None if reset else (color or None))
    if request.headers.get("HX-Request") == "true":
        # Found live: without an out-of-band swap of the icon rail the coloured letter there kept the old colour --
        # request.state.sidebar_projects is a snapshot from BEFORE the set_color() call above (same cause as the "New
        # project" case, see reload_sidebar_projects()). It looked like "can't save", although the colour had long
        # been in the database.
        reload_sidebar_projects(request, conn, user)
        return templates.TemplateResponse(
            request, "fragments/project_description_swap.html",
            {
                "project": p, "is_owner": True, "tab": "description",
                "active_project_id": project_id,
                "base_template": _base_template(request),
                **_sidebar_data(conn, storage, project_id),
            },
        )
    return templates.TemplateResponse(
        request, "project_description.html",
        {
            "project": p, "is_owner": True, "tab": "description",
            "base_template": _base_template(request),
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.post("/projects/{project_id}/rename")
async def project_rename(
    request: Request, project_id: str, name: str = Form(...), user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    p = projects_module.rename(conn, project_id, name=name.strip() or translate("Untitled", language_for(request)))
    return templates.TemplateResponse(
        request, "project_description.html",
        {
            "project": p, "is_owner": True, "tab": "description",
            "base_template": _base_template(request),
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.post("/projects/{project_id}/files")
async def file_upload(
    request: Request, project_id: str, file: UploadFile = File(...),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)

    content = await file.read()
    try:
        stored = storage.new_file(
            project_id, path="", name=file.filename, content=content,
            origin="upload", mime=file.content_type,
        )
    except FileConflict as exc:
        raise HTTPException(
            status_code=409,
            detail=translate(
                'File "{name}" already exists. Suggestion: {suggestion}', language_for(request),
                name=file.filename, suggestion=exc.suggestion,
            ),
        )
    activity_module.record(
        conn, project_id=project_id, user=user, kind="file_uploaded",
        text=f"{user.display_name} uploaded {stored.name}",
        target_type="file", target_id=stored.id,
    )

    # Uploaded files are indexed automatically, but not processed any further automatically. Runs in the
    # background, doesn't block the upload.
    if stored.mime in index_module.SUPPORTED_MIMES:
        media = request.app.state.media
        embed_model = request.app.state.job_runner.embed_model
        asyncio.create_task(index_module.index_file(conn, storage, media, stored, embed_model))

    if request.headers.get("HX-Request") == "true":
        return _context_list_response(request, p, "files", conn, storage)
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/threads")
async def thread_create(
    request: Request, project_id: str, title: str = Form("New conversation"),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    t = threads_module.create(conn, project_id, title=title)
    activity_module.record(
        conn, project_id=project_id, user=user, kind="thread_created",
        text=f"{user.display_name} started a new conversation: {title}",
        target_type="thread", target_id=t.id,
    )
    if request.headers.get("HX-Request") == "true":
        new_tab = {
            "id": f"thread-{t.id}", "type": "conversation", "title": t.title, "url": f"/threads/{t.id}",
            "project_id": p.id,
        }
        return _context_list_response(
            request, p, "conversations", conn, request.app.state.storage, new_tab=new_tab,
        )
    return RedirectResponse(url=f"/threads/{t.id}", status_code=303)


@router.post("/projects/{project_id}/tasks")
async def task_create(
    request: Request, project_id: str, title: str = Form(...), due_at: str = Form(""),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    tasks_module.create(
        conn, project_id, title=title, created_by_display_name=user.display_name,
        due_at=due_at or None,
    )
    if request.headers.get("HX-Request") == "true":
        return _context_list_response(request, p, "tasks", conn, request.app.state.storage)
    return RedirectResponse(url=f"/projects/{project_id}/tasks", status_code=303)


@router.post("/projects/{project_id}/tasks/{task_id}/done")
async def task_toggle_done(
    request: Request, project_id: str, task_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = tasks_module.get(conn, task_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Task not found")
    require_membership(conn, user, t.project_id)
    if t.done_at is None:
        tasks_module.mark_done(conn, task_id)
        activity_module.record(
            conn, project_id=t.project_id, user=user, kind="task_done",
            text=f"{user.display_name} completed a task: {t.title}",
            target_type="task", target_id=task_id,
        )
    else:
        tasks_module.mark_open(conn, task_id)
    if request.headers.get("HX-Request") == "true":
        p = projects_module.get(conn, project_id)
        return _context_list_response(request, p, "tasks", conn, request.app.state.storage)
    return RedirectResponse(url=f"/projects/{project_id}/tasks", status_code=303)


@router.post("/projects/{project_id}/tasks/{task_id}/delete")
async def task_delete(
    request: Request, project_id: str, task_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = tasks_module.get(conn, task_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Task not found")
    require_membership(conn, user, t.project_id)
    tasks_module.delete(conn, task_id)
    if request.headers.get("HX-Request") == "true":
        p = projects_module.get(conn, project_id)
        return _context_list_response(request, p, "tasks", conn, request.app.state.storage)
    return RedirectResponse(url=f"/projects/{project_id}/tasks", status_code=303)


def _thread_events(conn, storage, thread_id: str) -> list[dict]:
    messages = threads_module.list_messages(conn, thread_id)
    jobs = jobs_module.jobs_for_thread(conn, thread_id)
    return sorted(
        [{"kind": "message", "time": m.created_at, "data": m} for m in messages]
        + [
            {"kind": "job", "time": j.created_at, "context": _job_card_context(conn, storage, j)}
            for j in jobs
        ],
        key=lambda e: e["time"],
    )


def _thread_page(request: Request, conn, storage, t, user: User):
    templates = request.app.state.templates
    general_system_prompt = settings_module.get(conn).system_prompt
    return templates.TemplateResponse(
        request, "thread.html",
        {
            "thread": t, "events": _thread_events(conn, storage, t.id),
            "general_system_prompt": general_system_prompt,
            "base_template": _base_template(request), "project": projects_module.get(conn, t.project_id),
            "is_owner": user.is_admin or users_module.is_owner(conn, user.id, t.project_id),
            **_sidebar_data(conn, storage, t.project_id),
        },
    )


@router.get("/threads/{thread_id}")
async def thread_view(request: Request, thread_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    return _thread_page(request, conn, storage, t, user)


@router.post("/threads/{thread_id}/reply/{run_id}/stop")
async def reply_stop(
    request: Request, thread_id: str, run_id: str,
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    registry = request.app.state.run_registry
    try:
        if registry.get(run_id).thread_id != thread_id:
            raise KeyError(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Reply not found")
    await registry.stop(run_id)
    return Response(status_code=204)


@router.post("/threads/{thread_id}/rename")
async def thread_rename(
    request: Request, thread_id: str, title: str = Form(...), user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    if title.strip():
        threads_module.rename(conn, thread_id, title=title.strip())
    return RedirectResponse(url=f"/threads/{thread_id}", status_code=303)


@router.post("/threads/{thread_id}/system_prompt")
async def thread_set_system_prompt(
    request: Request, thread_id: str, system_prompt: str = Form(""),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)

    t = threads_module.set_system_prompt(conn, thread_id, system_prompt or None)
    return _thread_page(request, conn, storage, t, user)


@router.post("/threads/{thread_id}/messages")
async def message_send(
    request: Request, thread_id: str, content: str = Form(...),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    templates = request.app.state.templates
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)

    # The person wrote again: a reply still being written stops where it is (kept, marked as cut off).
    await request.app.state.run_registry.stop_thread(thread_id)

    # The tools of other plugins (the tool hub): before the reply and the decision, not only inside a job -- found
    # live 2026-12-11: tools switched on a minute earlier were missing from the first decision, so the model never
    # chose them.
    if request.app.state.hub is not None:
        await request.app.state.hub.refresh()

    # Read BEFORE inserting the new message -- otherwise it appears twice (once here in the context text, once as the
    # "goal" itself).
    thread_context = _thread_context_text(conn, thread_id)
    files = thread_file_lines(conn, thread_id)
    user_message = threads_module.add_message(conn, thread_id, role="user", content=content)

    # FAST PATH: the reply starts at once; the model begins it with JOB_MARKER when a tool is needed. Only then does
    # the slow decision below run (measured 2026-12-11: first words after ~0.75 s instead of ~5 s).
    run = request.app.state.run_registry.start(
        thread_id, offer_job=True,
        extra_note=("Files already present from earlier jobs in this chat:\n" + "\n".join(files)) if files else None,
    )
    await run.decided.wait()
    if run.status != "job":
        return templates.TemplateResponse(
            request,
            "fragments/reply_start.html",
            {"thread_id": thread_id, "run_id": run.id, "user_message": user_message, "text": "", "running": True},
        )

    # CLASSIFY: a single thinking step with an empty history (= the steps of THIS job, which doesn't exist yet)
    # decides whether this becomes a job or stays a normal conversation -- thread_context still provides earlier
    # messages/files of THIS chat. Found live: without it, a follow-up question about images created earlier was
    # never recognised as kind="tool", because the model knew nothing about them. If the decision is "tool", this
    # intent already made is passed on directly instead of asking the LLM a second time in the job loop.
    system_prompt_extra = threads_module.effective_system_prompt(conn, t)
    intent = await request.app.state.llm.next_step(
        content, registry.all(), history=[], system_prompt_extra=system_prompt_extra,
        thread_context=thread_context,
    )

    if intent.kind == "tool":
        job_runner = request.app.state.job_runner
        job = job_runner.create(thread_id=thread_id, project_id=t.project_id, goal=content)
        job_runner.start(job.id, intent=intent)
        job = jobs_module.get(conn, job.id)  # start() decides pause/continue synchronously
        context = _job_card_context(conn, request.app.state.storage, job)

        if job.status == "awaiting_confirmation":
            return templates.TemplateResponse(
                request, "fragments/job_start.html",
                {"context": context, "user_message": user_message},
            )
        return templates.TemplateResponse(
            request, "fragments/job_start_sse.html",
            {"context": context, "user_message": user_message},
        )

    if intent.kind == "done":
        reply_message = threads_module.add_message(
            conn, thread_id, role="assistant",
            content=intent.summary or intent.reason or "",
        )
        return templates.TemplateResponse(
            request,
            "fragments/two_messages.html",
            {"user_message": user_message, "reply": reply_message},
        )

    # kind == "conversation" although the reply asked for a job: the decision step knows the tools better -- a normal
    # conversation, streamed word by word.
    run = request.app.state.run_registry.start(thread_id)
    return templates.TemplateResponse(
        request,
        "fragments/reply_start.html",
        {"thread_id": thread_id, "run_id": run.id, "user_message": user_message, "text": "", "running": True},
    )


@router.get("/threads/{thread_id}/reply/{run_id}/events")
async def reply_events(
    request: Request, thread_id: str, run_id: str,
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    templates = request.app.state.templates
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    run = request.app.state.run_registry.get(run_id)
    lang = language_for(request)  # the fragments below are rendered without a request

    async def stream():
        while True:
            await run.event.wait()
            run.event.clear()
            fragment = templates.get_template("fragments/reply_content.html").render(
                text=run.text, lang=lang, running=run.status == "running", thread_id=thread_id, run_id=run.id,
            )
            yield sse_event("update", fragment)
            if run.status != "running":
                yield sse_event("done", "")
                return
            if await request.is_disconnected():
                return

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.post("/jobs/{job_id}/confirm")
async def job_confirm(request: Request, job_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    templates = request.app.state.templates
    job = jobs_module.get(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_membership(conn, user, job.project_id)
    if job.status != "awaiting_confirmation":
        raise HTTPException(status_code=409, detail="Job is already running or has finished")

    request.app.state.job_runner.confirm(job_id)

    # confirm() sets the status to "running" synchronously (see JobRunner) -- read again, otherwise the fragment still
    # shows the old awaiting_confirmation state.
    job = jobs_module.get(conn, job_id)
    context = _job_card_context(conn, request.app.state.storage, job)
    return templates.TemplateResponse(request, "fragments/job_card.html", {"context": context})


@router.post("/jobs/{job_id}/tool-confirmations/{confirmation_id}")
async def job_tool_confirmation(
    request: Request, job_id: str, confirmation_id: str, allow: str = Form(...),
    user: User = Depends(current_user),
):
    # A tool of another plugin that asks first (assistant/tools/hub.py): the person's yes or no, from the job card --
    # only for a question this job is really waiting for, and never reachable for the model.
    from assistant.tools import hub as hub_module
    conn = request.app.state.conn
    templates = request.app.state.templates
    job = jobs_module.get(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_membership(conn, user, job.project_id)
    if confirmation_id not in {p["id"] for p in hub_module.pending_for_job(job_id)}:
        raise HTTPException(status_code=404, detail="This job isn't waiting for that answer")
    hub = request.app.state.hub
    if hub is None:
        raise HTTPException(status_code=409, detail="No connection to the gateway's tools")
    try:
        await hub.decide(confirmation_id, allow == "1")
    except hub_module.HubToolError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    context = _job_card_context(conn, request.app.state.storage, job)
    return templates.TemplateResponse(request, "fragments/job_card.html", {"context": context})


@router.post("/jobs/{job_id}/resume")
async def job_resume(
    request: Request, job_id: str, hint: str = Form(""),
    user: User = Depends(current_user),
):
    # Resuming after a stagnation pause -- deliberately NOT confirm() (that would wrongly set confirmed_at, see
    # JobRunner.resume()).
    conn = request.app.state.conn
    templates = request.app.state.templates
    job = jobs_module.get(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_membership(conn, user, job.project_id)
    if job.status != "awaiting_confirmation":
        raise HTTPException(status_code=409, detail="Job is already running or has finished")

    request.app.state.job_runner.resume(job_id, hint=hint)

    job = jobs_module.get(conn, job_id)
    context = _job_card_context(conn, request.app.state.storage, job)
    return templates.TemplateResponse(request, "fragments/job_card.html", {"context": context})


@router.post("/jobs/{job_id}/files/{file_id}/roll-back")
async def file_roll_back(
    request: Request, job_id: str, file_id: str, user: User = Depends(current_user),
):
    # Rolling back is a plain file action (no job step) -- the button lives in the job card's artifact block, so the
    # same card is rendered again here so it updates in place.
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    job = jobs_module.get(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_membership(conn, user, job.project_id)

    try:
        storage.roll_back(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    context = _job_card_context(conn, storage, job)
    return templates.TemplateResponse(request, "fragments/job_card.html", {"context": context})


@router.get("/jobs/{job_id}/events")
async def job_events(request: Request, job_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    job = jobs_module.get(conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    require_membership(conn, user, job.project_id)
    event = request.app.state.job_runner.event_for(job_id)
    lang = language_for(request)  # the fragments below are rendered without a request

    async def stream():
        while True:
            await event.wait()
            event.clear()
            job = jobs_module.get(conn, job_id)
            context = _job_card_context(conn, storage, job)
            fragment = templates.get_template("fragments/job_card_content.html").render(context=context, lang=lang)
            yield sse_event("update", fragment)
            if job.status != "running":
                yield sse_event("done", "")
                return
            if await request.is_disconnected():
                return

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.get("/files/{file_id}/content")
async def file_content(request: Request, file_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    content = storage.read_content(file_id)
    return Response(content=content, media_type=file.mime or "application/octet-stream")


@router.get("/files/{file_id}/thumbnail")
async def file_thumbnail(request: Request, file_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    if file.mime != "application/pdf":
        raise HTTPException(status_code=404, detail="No thumbnail for this file type")
    image = storage.thumbnail(file_id)
    return Response(content=image, media_type="image/png")


@router.post("/files/{file_id}/transcript")
async def file_transcript_save(
    request: Request, file_id: str, text: str = Form(...), user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    if file.mime not in index_module.AUDIO_VIDEO_MIMES:
        raise HTTPException(status_code=404, detail="No transcript for this file type")
    media = request.app.state.media
    embed_model = request.app.state.job_runner.embed_model
    await index_module.update_transcript(conn, storage, media, file, embed_model, text)
    return RedirectResponse(url=f"/projects/{file.project_id}", status_code=303)


@router.get("/files/{file_id}/content/{version}")
async def file_content_version(
    request: Request, file_id: str, version: int, user: User = Depends(current_user),
):
    # The basis for the image diff (old/new image side by side) and the version history (download per row) -- like
    # file_content, but a given version instead of the current one.
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
        content = storage.read_version(file_id, version)
    except KeyError:
        raise HTTPException(status_code=404, detail="File or version not found")
    require_membership(conn, user, file.project_id)
    return Response(content=content, media_type=file.mime or "application/octet-stream")


@router.get("/files/{file_id}/versions")
async def file_versions(request: Request, file_id: str, user: User = Depends(current_user)):
    # Multi-step version history -- a page of its own instead of only the one-step roll-back button in the job card.
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    versions = storage.list_versions(file_id)
    return templates.TemplateResponse(
        request, "file_versions.html",
        {
            "file": file, "versions": versions, "project": projects_module.get(conn, file.project_id),
            **_sidebar_data(conn, storage, file.project_id),
        },
    )


@router.post("/files/{file_id}/versions/{version}/restore")
async def file_version_restore(
    request: Request, file_id: str, version: int, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    try:
        previous_file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, previous_file.project_id)
    try:
        storage.roll_back(file_id, target_version=version)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    file = storage.get_file(file_id)
    versions = storage.list_versions(file_id)
    return templates.TemplateResponse(
        request, "file_versions.html",
        {
            "file": file, "versions": versions, "project": projects_module.get(conn, file.project_id),
            **_sidebar_data(conn, storage, file.project_id),
        }
    )


@router.get("/projects/{project_id}/members")
async def members_view(request: Request, project_id: str, user: User = Depends(current_user)):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    members = users_module.list_members(conn, project_id)
    return templates.TemplateResponse(
        request, "members.html",
        {"project": p, "members": members, "people": _selectable_people(conn, members),
         **_sidebar_data(conn, storage, project_id)},
    )


def _selectable_people(conn, members) -> list:
    """Who can become a member: people who have opened the assistant at least once (unified identity)."""
    already = {m["id"] if isinstance(m, dict) else getattr(m, "id", None) for m in members}
    return [u for u in users_module.all_active(conn) if u.id not in already]


@router.post("/projects/{project_id}/members")
async def member_add(
    request: Request, project_id: str,
    user_id: str = Form(...), role: str = Form("editor"),
    user: User = Depends(current_user),
):
    conn = request.app.state.conn
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)

    try:
        new_member = users_module.get(conn, user_id)
        users_module.add_member(conn, project_id, new_member.id, role=role)
    except (KeyError, ValueError) as exc:
        members = users_module.list_members(conn, project_id)
        error = translate("Unknown person" if isinstance(exc, KeyError) else str(exc), language_for(request))
        return templates.TemplateResponse(
            request, "members.html",
            {"project": p, "members": members, "people": _selectable_people(conn, members), "error": error},
            status_code=400,
        )
    activity_module.record(
        conn, project_id=project_id, user=user, kind="member_added",
        text=f"{user.display_name} added {new_member.display_name} to the project",
        target_type=None, target_id=None,
    )
    return RedirectResponse(url=f"/projects/{project_id}/members", status_code=303)


@router.post("/projects/{project_id}/members/{user_id}/remove")
async def member_remove(
    request: Request, project_id: str, user_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    users_module.remove_member(conn, project_id, user_id)
    return RedirectResponse(url=f"/projects/{project_id}/members", status_code=303)


@router.post("/threads/{thread_id}/messages/{message_id}/trash")
async def message_trash(
    request: Request, thread_id: str, message_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    threads_module.trash_message(conn, message_id)
    return RedirectResponse(url=f"/threads/{thread_id}", status_code=303)


@router.post("/threads/{thread_id}/messages/{message_id}/restore")
async def message_restore(
    request: Request, thread_id: str, message_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    threads_module.restore_message(conn, message_id)
    return RedirectResponse(url=f"/threads/{thread_id}", status_code=303)


@router.post("/threads/{thread_id}/messages/{message_id}/delete")
async def message_delete(
    request: Request, thread_id: str, message_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_owner(conn, user, t.project_id)
    try:
        threads_module.delete_message_permanently(conn, message_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    deletion_log_module.record(
        conn, kind="message", entity_id=message_id, project_id=t.project_id,
        deleted_by_display=user.display_name,
    )
    return RedirectResponse(url=f"/threads/{thread_id}", status_code=303)


@router.post("/threads/{thread_id}/trash")
async def thread_trash(
    request: Request, thread_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    threads_module.trash(conn, thread_id)
    return RedirectResponse(url=f"/projects/{t.project_id}", status_code=303)


@router.post("/threads/{thread_id}/restore")
async def thread_restore(
    request: Request, thread_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_membership(conn, user, t.project_id)
    threads_module.restore(conn, thread_id)
    return RedirectResponse(url=f"/threads/{thread_id}", status_code=303)


@router.post("/threads/{thread_id}/delete")
async def thread_delete(
    request: Request, thread_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    t = threads_module.get(conn, thread_id)
    if t is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_owner(conn, user, t.project_id)
    project_id = t.project_id
    try:
        threads_module.delete_permanently(conn, thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    deletion_log_module.record(
        conn, kind="thread", entity_id=thread_id, project_id=project_id,
        deleted_by_display=user.display_name,
    )
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/files/{file_id}/trash")
async def file_trash(
    request: Request, project_id: str, file_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    storage.archive(file_id)
    if request.headers.get("HX-Request") == "true":
        p = projects_module.get(conn, project_id)
        return _context_list_response(request, p, "files", conn, storage)
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/files/{file_id}/restore")
async def file_restore(
    request: Request, project_id: str, file_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_membership(conn, user, file.project_id)
    storage.restore(file_id)
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/files/{file_id}/delete")
async def file_delete(
    request: Request, project_id: str, file_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    try:
        file = storage.get_file(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="File not found")
    require_owner(conn, user, file.project_id)
    if file.archived_at is None:
        raise HTTPException(
            status_code=409, detail=translate(
                "File {id} must be in the trash before it can be deleted permanently", language_for(request),
                id=repr(file_id),
            ),
        )
    # doc_chunks.file_id has a FOREIGN KEY on files(id) -- must be cleared before delete_permanently(), otherwise
    # the DELETE FROM files fails with an IntegrityError for every indexed file.
    index_module.delete_chunks_for_file(conn, file_id)
    storage.delete_permanently(file_id)
    deletion_log_module.record(
        conn, kind="file", entity_id=file_id, project_id=file.project_id,
        deleted_by_display=user.display_name,
    )
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.get("/projects/{project_id}/trash")
async def project_trash_view(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    templates = request.app.state.templates
    p = projects_module.get(conn, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    files = [
        f for f in storage.files_for_project(project_id, include_archived=True)
        if f.archived_at is not None
    ]
    thread_list = [
        t for t in threads_module.list_for_project(conn, project_id, include_deleted=True)
        if t.deleted_at is not None
    ]
    is_owner = user.is_admin or users_module.is_owner(conn, user.id, project_id)
    return templates.TemplateResponse(
        request, "trash.html",
        {
            "project": p, "files": files, "threads": thread_list, "is_owner": is_owner,
            **_sidebar_data(conn, storage, project_id),
        },
    )


@router.post("/projects/{project_id}/trash")
async def project_trash(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    projects_module.archive(conn, project_id)
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/restore")
async def project_restore(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_membership(conn, user, project_id)
    projects_module.restore(conn, project_id)
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)


@router.post("/projects/{project_id}/delete")
async def project_delete(
    request: Request, project_id: str, user: User = Depends(current_user),
):
    conn = request.app.state.conn
    storage = request.app.state.storage
    if projects_module.get(conn, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_owner(conn, user, project_id)
    try:
        projects_module.delete_permanently(conn, storage, project_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    deletion_log_module.record(
        conn, kind="project", entity_id=project_id, project_id=None,
        deleted_by_display=user.display_name,
    )
    return RedirectResponse(url="/", status_code=303)


@router.get("/admin/deletion-log")
async def deletion_log_view(request: Request, user: User = Depends(current_user)):
    conn = request.app.state.conn
    templates = request.app.state.templates
    require_admin(user)
    entries = deletion_log_module.list_all(conn)
    return templates.TemplateResponse(request, "admin_deletion_log.html", {"entries": entries})
