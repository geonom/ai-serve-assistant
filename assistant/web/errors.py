"""Friendly error pages instead of raw JSON (UX review: 401/403/404/409 used to look like an unstyled
{"detail": "..."} -- like a crash, not like an understandable response)."""
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import Response

from assistant.web.i18n import language_for, translate

HEADINGS = {
    401: "Not signed in",
    403: "No access",
    404: "Not found",
    409: "That isn't possible right now",
}


async def show(request: Request, exc: StarletteHTTPException) -> Response:
    templates = request.app.state.templates
    # /api/v1 answers other programs -- never translated.
    lang = "en" if request.url.path.startswith("/api/") else language_for(request)
    # The English texts are the keys (HEADINGS, the routes' HTTPException details) -- a detail without a German entry
    # (e.g. one carrying an id) stays English.
    if exc.status_code in HEADINGS:
        heading = translate(HEADINGS[exc.status_code], lang)
    else:
        heading = translate("Error {code}", lang, code=exc.status_code)
    detail = translate(exc.detail, lang) if isinstance(exc.detail, str) else exc.detail
    # Dual mode like every other route (see routes.py::_base_template) -- otherwise an error in the middle of an htmx
    # request (e.g. a file upload conflict) returns the FULL page (icon rail + sidebar + everything), which is then
    # swapped into the context list via outerHTML and duplicates the whole navigation -- found live.
    base_template = "tab_empty.html" if request.headers.get("HX-Request") == "true" else "base.html"
    return templates.TemplateResponse(
        request, "error.html",
        {"heading": heading, "detail": detail, "base_template": base_template, "lang": lang},
        status_code=exc.status_code,
    )
