"""Languages of the web interface: English is the source, German lives in i18n_de.py as a table English -> German
(the same idea as ai-serve's dashboard, frontend/i18n.js + i18n.de.js). A missing entry simply shows the English.

- `language_for(request)`: the cookie `lang` ("en" / "de", set by the switcher in the settings) wins; without it the
  browser's Accept-Language decides (its first supported language); otherwise English.
- `translate(text, lang, **vars)`: looks the English text up, then fills `{placeholder}`s -- the English text is the
  key, so a template writes `t("{n} files", n=count)`, never a pre-formatted string.
- In templates `t(...)` is a Jinja global that finds the language itself (see `install`): from a `lang` variable in
  the template context (SSE fragments rendered without a request pass it), else from the `request` every
  TemplateResponse carries.

Not translated on purpose: tool names, file names, the model's own answers, log messages and the /api/v1 answers.
"""
from jinja2 import pass_context
from starlette.requests import Request

from assistant.web.i18n_de import DE

SUPPORTED = ("en", "de")
DEFAULT = "en"
COOKIE = "lang"
TABLES = {"de": DE}

# The texts static/tabs.js, static/file_preview.js and static/voice_cases.js show -- base.html hands them over as window.I18N.
JS_STRINGS = (
    "Back to the workspace",
    "Overview",
    "Close",
    "No tab open. Pick a conversation or a file on the left.",
    "There is no preview for this file type.",
    "Download",
    "Transcript",
    "No transcript yet.",
    "Save transcript",
    "Loading …",
    "Record",
    "Stop",
    "Recording ...",
    "Transcribing ...",
    "Saved.",
    "Not saved:",
    "No microphone access.",
    "Speech recognition didn't answer -- type what you said.",
    "This browser can't record here (it needs this computer's address, e.g. localhost).",
    "Recognized:",
)


def _from_accept_language(header: str) -> str | None:
    choices = []
    for position, part in enumerate(header.split(",")):
        pieces = part.strip().split(";")
        tag = pieces[0].strip().lower()
        if not tag:
            continue
        quality = 1.0
        for param in pieces[1:]:
            name, _, value = param.strip().partition("=")
            if name.strip() == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        if quality <= 0:
            continue
        choices.append((-quality, position, tag.split("-")[0]))
    for _, _, primary in sorted(choices):
        if primary in SUPPORTED:
            return primary
    return None


def language_for(request: Request | None) -> str:
    if request is None:
        return DEFAULT
    cached = getattr(request.state, "lang", None)
    if cached:
        return cached
    chosen = request.cookies.get(COOKIE)
    lang = chosen if chosen in SUPPORTED else (
        _from_accept_language(request.headers.get("accept-language", "")) or DEFAULT
    )
    request.state.lang = lang
    return lang


def translate(text: str, lang: str, **vars) -> str:
    table = TABLES.get(lang)
    out = table.get(text, text) if table else text
    # Only fill when asked: free texts (an error's detail, a file name) may contain braces of their own.
    return out.format(**vars) if vars else out


def js_table(lang: str) -> dict:
    table = TABLES.get(lang) or {}
    return {s: table[s] for s in JS_STRINGS if s in table}


def context_language(ctx) -> str:
    lang = ctx.get("lang")
    if lang in SUPPORTED:
        return lang
    return language_for(ctx.get("request"))


@pass_context
def _t(ctx, text: str, **vars) -> str:
    return translate(text, context_language(ctx), **vars)


@pass_context
def _current_lang(ctx) -> str:
    return context_language(ctx)


@pass_context
def _js_i18n(ctx) -> dict:
    return js_table(context_language(ctx))


def install(env) -> None:
    env.globals["t"] = _t
    env.globals["current_lang"] = _current_lang
    env.globals["js_i18n"] = _js_i18n
