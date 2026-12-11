"""The assistant for other apps, through ai-serve's gateway (capability `assistant`, the gateway's /v1/assistant/jobs;
ai-serve docs/plugins.md): a job is a goal in words, optionally with files; it runs like a job in the assistant's own
page (plan, steps, tools, checks), in a project "From other apps" of the person asking, and answers with the
assistant's final text and the files it made. Everything stays visible in the assistant's page afterwards.

Job answers follow ai-serve's job contract (`normalize_job`): status queued | running | done | failed | cancelled,
`message` while it runs (also when it waits for a person: a larger plan or a tool that asks first), `result.text`,
`result.files` [{name, type, url}] under this plugin's own paths, `result.data` {steps, project_id, thread_id}.

Who asks: the same identity rules as the page (assistant/web/auth.py) -- the gateway calls from this machine, which
counts as the owner. Tests: tests/test_web_api.py."""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import mimetypes
import re

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from assistant import jobs as jobs_module
from assistant import projects as projects_module
from assistant import threads as threads_module
from assistant import users as users_module
from assistant.knowledge import index as index_module
from assistant.storage import FileConflict
from assistant.users import User
from assistant.web.auth import current_user, require_membership

router = APIRouter()
API_PROJECT = "From other apps"
MAX_GOAL = 20_000
MAX_FILES = 20
MAX_FILE_BYTES = 50 * 1024 * 1024
_NAME = re.compile(r"[^A-Za-z0-9._ -]+")
STATUS = {"awaiting_confirmation": "running", "running": "running", "done": "done", "failed": "failed",
          "cancelled": "cancelled"}


def _api_project(conn, user: User) -> projects_module.Project:
    """The person's project for jobs from other apps (made the first time)."""
    mine = (projects_module.all(conn) if user.is_admin else users_module.projects_for_user(conn, user.id))
    found = next((p for p in mine if p.name == API_PROJECT and p.archived_at is None), None)
    if found is not None:
        return found
    p = projects_module.create(conn, name=API_PROJECT, kind="personal")
    if not user.is_admin:
        users_module.add_member(conn, p.id, user.id, role="owner")
    return p


def _safe_name(name: str) -> str:
    base = _NAME.sub("_", name or "file").strip(" ._") or "file"
    return base[:120]


def _parse(body) -> tuple[str, list[tuple[str, bytes]], bool]:
    if not isinstance(body, dict) or not set(body) <= {"goal", "files", "confirm_plan"}:
        raise HTTPException(status_code=400, detail='expected {"goal": str, "files"?: [{name, data_base64}], '
                                                    '"confirm_plan"?: bool}')
    goal = body.get("goal")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > MAX_GOAL:
        raise HTTPException(status_code=400, detail=f"goal: 1 to {MAX_GOAL} characters")
    files = []
    raw_files = body.get("files") or []
    if not isinstance(raw_files, list) or len(raw_files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"files: a list of at most {MAX_FILES}")
    for f in raw_files:
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not isinstance(f.get("data_base64"), str):
            raise HTTPException(status_code=400, detail="each file: {name, data_base64}")
        try:
            data = base64.b64decode(f["data_base64"], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail=f"{f['name']}: data_base64 is not base64")
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{f['name']}: larger than 50 MB")
        files.append((_safe_name(f["name"]), data))
    confirm = body.get("confirm_plan", False)
    if not isinstance(confirm, bool):
        raise HTTPException(status_code=400, detail="confirm_plan: true or false")
    return goal.strip(), files, confirm


@router.post("/api/v1/jobs", status_code=202)
async def create_job(request: Request, body=Body(...), user: User = Depends(current_user)):
    goal, files, confirm_plan = _parse(body)
    conn, storage = request.app.state.conn, request.app.state.storage
    project = _api_project(conn, user)
    references = []
    for name, data in files:
        try:
            stored = storage.new_file(project.id, path="", name=name, content=data, origin="upload",
                                      mime=mimetypes.guess_type(name)[0])
        except FileConflict as exc:
            stored = storage.new_file(project.id, path="", name=exc.suggestion, content=data, origin="upload",
                                      mime=mimetypes.guess_type(name)[0])
        references.append(f"[file_id={stored.id} name={stored.name}]")
        if stored.mime in index_module.SUPPORTED_MIMES:
            asyncio.create_task(index_module.index_file(conn, storage, request.app.state.media, stored,
                                                        request.app.state.job_runner.embed_model))
    text = goal + ("\n\nFiles: " + " ".join(references) if references else "")
    thread = threads_module.create(conn, project.id, title=goal[:60])
    threads_module.add_message(conn, thread.id, "user", text)
    runner = request.app.state.job_runner
    job = runner.create(thread.id, project.id, text)
    if confirm_plan:
        jobs_module.set_confirmed(conn, job.id)        # the caller looked at it already: no plan pause
    runner.start(job.id)
    return JSONResponse(status_code=202, content={"id": job.id, "status": "queued"})


def _own_job(request: Request, job_id: str, user: User) -> jobs_module.Job:
    job = jobs_module.get(request.app.state.conn, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    require_membership(request.app.state.conn, user, job.project_id)
    return job


def _view(request: Request, job: jobs_module.Job) -> dict:
    from assistant.tools import hub as hub_module
    conn, storage = request.app.state.conn, request.app.state.storage
    steps = jobs_module.list_steps(conn, job.id)
    status = STATUS.get(job.status, "running")
    message = ""
    if job.status == "awaiting_confirmation":
        message = ("waiting for a person: open the assistant to look at the plan or to continue the job"
                   f" (project \"{API_PROJECT}\")")
    elif hub_module.pending_for_job(job.id):
        message = "waiting for a person's yes to a tool call (the assistant's job card or ai-serve's dashboard)"
    elif job.status == "running":
        running = next((s for s in steps if s.status == "running"), None)
        message = f"working: {running.tool}" if running else "thinking about the next step"
    out = {"id": job.id, "status": status, "message": message[:300], "error": job.error or None}
    if status in ("done", "failed", "cancelled"):
        files = []
        for a in jobs_module.list_artifacts(conn, job.id):
            f = storage.get_file(a.file_id)
            files.append({"name": _safe_name(f.name), "type": f.mime or "application/octet-stream",
                          "url": f"/api/v1/jobs/{job.id}/files/{f.id}"})
        answer = next((m.content for m in reversed(threads_module.list_messages(conn, job.thread_id))
                       if m.role == "assistant"), "")
        out["result"] = {"text": answer, "files": files, "data": {
            "project_id": job.project_id, "thread_id": job.thread_id,
            "steps": [{"ordinal": s.ordinal, "tool": s.tool, "status": s.status, "error": s.error} for s in steps]}}
    return out


@router.get("/api/v1/jobs/{job_id}")
async def get_job(request: Request, job_id: str, user: User = Depends(current_user)):
    return _view(request, _own_job(request, job_id, user))


@router.post("/api/v1/jobs/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str, user: User = Depends(current_user)):
    job = _own_job(request, job_id, user)
    request.app.state.job_runner.cancel(job.id)
    return _view(request, jobs_module.get(request.app.state.conn, job.id))


@router.get("/api/v1/jobs/{job_id}/files/{file_id}")
async def job_file(request: Request, job_id: str, file_id: str, user: User = Depends(current_user)):
    job = _own_job(request, job_id, user)
    conn, storage = request.app.state.conn, request.app.state.storage
    if file_id not in {a.file_id for a in jobs_module.list_artifacts(conn, job.id)}:
        raise HTTPException(status_code=404, detail="no such file in this job")
    f = storage.get_file(file_id)
    return Response(content=storage.read_content(file_id), media_type=f.mime or "application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{_safe_name(f.name)}"'})


@router.get("/api/v1/capabilities")
async def capabilities(user: User = Depends(current_user)):
    """What the assistant can use right now (its own tools and the switched-on tools of other plugins)."""
    from assistant.tools import registry
    return {"tools": sorted(d.name for d in registry.all())}
