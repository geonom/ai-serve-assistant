import sqlite3
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from assistant import projects as projects_module
from assistant.job_runner import JobRunner
from assistant.llm import LLM
from assistant.media_client import MediaClient
from assistant.storage import Storage
from assistant.voice_cases import VoiceCaseStore
from assistant.web import errors as errors_module
from assistant.web import i18n as i18n_module
from assistant.web import api, routes
from assistant.web import timefmt as timefmt_module
from assistant.web.runs import RunRegistry

BASE = Path(__file__).parent


def create_app(
    conn: sqlite3.Connection,
    storage: Storage,
    llm: LLM,
    media: MediaClient,
    auth_mode: str = "unified",   # "test_without_login" only in tests
    hub=None,                     # assistant.tools.hub.HubClient: tools of other ai-serve plugins (None: none)
) -> FastAPI:
    app = FastAPI(title="Assistant")
    app.state.conn = conn
    app.state.storage = storage
    app.state.llm = llm
    app.state.media = media
    app.state.auth_mode = auth_mode
    app.state.run_registry = RunRegistry(conn, llm)
    app.state.hub = hub
    app.state.job_runner = JobRunner(conn, storage, llm, media, hub=hub)
    # spoken test cases recorded on /voice-cases, next to the projects in ASSISTANT_DATA
    app.state.voice_cases = VoiceCaseStore(storage.base_path.parent / "voice_cases")
    app.state.templates = Jinja2Templates(directory=BASE / "templates")
    app.state.templates.env.filters["time"] = timefmt_module.time_filter
    app.state.templates.env.filters["datetime"] = timefmt_module.datetime_filter
    i18n_module.install(app.state.templates.env)   # t(...) in every template, in the request's language
    app.state.templates.env.filters["effective_color"] = projects_module.effective_color
    app.state.templates.env.filters["contrast_color"] = projects_module.contrast_color
    app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
    app.include_router(api.router)       # for other apps, through the gateway (capability `assistant`)
    app.include_router(routes.router)
    app.add_exception_handler(StarletteHTTPException, errors_module.show)
    return app
