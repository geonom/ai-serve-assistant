"""German for the web interface: English stays the source, assistant/web/i18n_de.py translates it, a missing entry
shows English. The language comes from the cookie `lang`, else Accept-Language, else English."""
import re
import string
from datetime import datetime, timezone
from pathlib import Path

import pytest
from starlette.requests import Request

from assistant import deletion_log as deletion_log_module
from assistant import threads as threads_module
from assistant.llm import Intent
from assistant.web import i18n, routes, timefmt
from assistant.web.i18n_de import DE

TEMPLATES = Path(i18n.__file__).parent / "templates"
STATIC = Path(i18n.__file__).parent / "static"
GERMAN = {"Accept-Language": "de-DE,de;q=0.9,en;q=0.8"}


def _request(headers: dict | None = None, cookies: dict | None = None) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    if cookies:
        raw.append((b"cookie", "; ".join(f"{k}={v}" for k, v in cookies.items()).encode()))
    return Request({"type": "http", "headers": raw, "method": "GET", "path": "/", "query_string": b""})


# --- choosing the language -----------------------------------------------------------------------------------------

def test_english_without_any_hint():
    assert i18n.language_for(_request()) == "en"


@pytest.mark.parametrize("header, expected", [
    ("de", "de"),
    ("de-AT", "de"),
    ("en-US,en;q=0.9,de;q=0.8", "en"),
    ("fr-FR,fr;q=0.9,de;q=0.8", "de"),       # first SUPPORTED language
    ("fr-FR,es;q=0.5", "en"),                # none supported: English
    ("en;q=0.3,de;q=0.7", "de"),             # by quality, not by position
    ("de;q=0,en", "en"),                     # q=0 means "not this one"
])
def test_accept_language(header, expected):
    assert i18n.language_for(_request({"Accept-Language": header})) == expected


def test_cookie_wins_over_the_browser():
    assert i18n.language_for(_request(GERMAN, cookies={"lang": "en"})) == "en"
    assert i18n.language_for(_request({"Accept-Language": "en"}, cookies={"lang": "de"})) == "de"


def test_unknown_cookie_value_is_ignored():
    assert i18n.language_for(_request(GERMAN, cookies={"lang": "xx"})) == "de"


def test_translate_fills_placeholders_after_translating():
    assert i18n.translate("Show all {n} steps", "de", n=4) == "Alle 4 Schritte anzeigen"
    assert i18n.translate("Show all {n} steps", "en", n=4) == "Show all 4 steps"


def test_missing_entry_shows_english():
    assert i18n.translate("Something nobody translated", "de") == "Something nobody translated"


def test_text_with_braces_is_left_alone_without_values():
    assert i18n.translate("a {weird} detail", "de") == "a {weird} detail"


# --- pages and fragments -------------------------------------------------------------------------------------------

async def test_page_is_english_by_default(client, project):
    r = await client.get(f"/projects/{project.id}")
    assert r.status_code == 200
    assert '<html lang="en">' in r.text
    assert "No conversations yet." in r.text
    assert "Gespräche" not in r.text


async def test_page_is_german_with_accept_language(client, project):
    r = await client.get(f"/projects/{project.id}", headers=GERMAN)
    assert '<html lang="de">' in r.text
    assert "Noch keine Gespräche." in r.text
    assert "Neues Gespräch" in r.text
    assert "No conversations yet." not in r.text


async def test_page_is_german_with_the_cookie(client):
    client.cookies.set("lang", "de")
    r = await client.get("/settings")
    assert "<h1>Einstellungen</h1>" in r.text
    assert "Für alle geltende Einstellungen" in r.text


async def test_htmx_fragment_is_german(client, project):
    r = await client.post(
        f"/projects/{project.id}/tasks", data={"title": "Water the plants"},
        headers={**GERMAN, "HX-Request": "true"},
    )
    assert r.status_code == 200
    assert "Water the plants" in r.text           # the person's own text stays as written
    assert 'placeholder="Neue Aufgabe"' in r.text
    assert 'title="Löschen"' in r.text
    assert "<html" not in r.text


async def test_overlay_fragment_is_german(client):
    r = await client.get("/", headers={**GERMAN, "HX-Request": "true"})
    assert "Übersicht" in r.text
    assert "Dashboard anpassen" in r.text


async def _sse_events(client, url):
    events, event, data_lines = [], None, []
    async with client.stream("GET", url) as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: "):])
            elif line == "" and event is not None:
                events.append((event, "\n".join(data_lines)))
                event, data_lines = None, []
    return events


async def _last_job_card_update(client, conn, project, fake_llm, headers: dict) -> str:
    t = threads_module.create(conn, project.id, title="Test")
    fake_llm.intents["Make a bar chart"] = [
        Intent(
            kind="tool", reason="I'll make a bar chart.", tool="chart.bar",
            arguments={"title": "Revenue", "categories": ["Jan", "Feb"], "values": [10, 20]},
        ),
        Intent(kind="done", summary="Chart created."),
    ]
    r = await client.post(f"/threads/{t.id}/messages", data={"content": "Make a bar chart"}, headers=headers)
    assert r.status_code == 200
    url = re.search(r'sse-connect="([^"]+)"', r.text).group(1)
    client.headers.update(headers)   # the browser's EventSource sends the same Accept-Language
    updates = [d for e, d in await _sse_events(client, url) if e == "update"]
    return updates[-1]


async def test_sse_job_card_fragment_is_german(client, conn, project, fake_llm):
    card = await _last_job_card_update(client, conn, project, fake_llm, GERMAN)
    assert "✓ Fertig" in card
    assert "chart.bar" in card               # tool names are never translated
    assert "herunterladen" in card           # "{name} herunterladen"
    assert "Schritte anzeigen" in card       # inside a macro too


async def test_sse_job_card_fragment_is_english_by_default(client, conn, project, fake_llm):
    card = await _last_job_card_update(client, conn, project, fake_llm, {})
    assert "✓ Done" in card


async def test_error_page_is_german(client):
    r = await client.get("/projects/doesnotexist", headers=GERMAN)
    assert r.status_code == 404
    assert "Nicht gefunden" in r.text
    assert "Projekt nicht gefunden" in r.text


async def test_language_switch_sets_and_clears_the_cookie(client):
    r = await client.post("/settings/language", data={"lang": "de"}, headers={"HX-Request": "true"})
    assert r.status_code == 200
    assert r.headers["HX-Refresh"] == "true"
    assert client.cookies.get("lang") == "de"
    page = await client.get("/settings")
    assert "<h1>Einstellungen</h1>" in page.text
    assert '<option value="de" lang="de" selected>' in page.text

    await client.post("/settings/language", data={"lang": ""}, headers={"HX-Request": "true"})
    assert client.cookies.get("lang") is None
    page = await client.get("/settings")
    assert "<h1>Settings</h1>" in page.text


async def test_language_switch_without_htmx_redirects_to_the_settings(client):
    r = await client.post("/settings/language", data={"lang": "de"})
    assert r.status_code == 200
    assert str(r.url).endswith("/settings")
    assert "<h1>Einstellungen</h1>" in r.text


async def test_js_gets_its_german_texts(client, project):
    r = await client.get(f"/projects/{project.id}", headers=GERMAN)
    assert '"Back to the workspace": "Zur\\u00fcck zum Arbeitsbereich"' in r.text or \
        '"Back to the workspace": "Zurück zum Arbeitsbereich"' in r.text
    r = await client.get(f"/projects/{project.id}")
    assert "window.I18N = {};" in r.text


def test_every_js_text_is_used_and_has_german():
    scripts = (STATIC / "tabs.js").read_text() + (STATIC / "file_preview.js").read_text() + (STATIC / "voice_cases.js").read_text()
    used = set(re.findall(r'tx\("((?:[^"\\]|\\.)*)"\)', scripts))
    assert used == set(i18n.JS_STRINGS)
    assert [s for s in i18n.JS_STRINGS if s not in DE] == []


# --- dates ---------------------------------------------------------------------------------------------------------

NOW = datetime(2026, 8, 20, 17, 0, 0, tzinfo=timezone.utc)


def test_german_dates():
    old = "2026-08-06T09:05:00+00:00"
    assert timefmt.format_time(old, now=NOW, lang="de") == "06.08.2026"
    assert timefmt.format_time(old, now=NOW) == "2026-08-06"
    assert timefmt.format_datetime(old, lang="de") == "06.08.2026 09:05"
    assert timefmt.format_datetime(old) == "2026-08-06 09:05"


def test_german_relative_times():
    assert timefmt.format_time("2026-08-20T16:59:30+00:00", now=NOW, lang="de") == "gerade eben"
    assert timefmt.format_time("2026-08-20T16:55:00+00:00", now=NOW, lang="de") == "vor 5 Minuten"
    assert timefmt.format_time("2026-08-20T16:00:00+00:00", now=NOW, lang="de") == "vor 1 Stunde"
    assert timefmt.format_time("2026-08-19T12:00:00+00:00", now=NOW, lang="de") == "gestern"


async def test_deletion_log_shows_german_dates(client, conn):
    deletion_log_module.record(conn, kind="file", entity_id="f1", project_id=None, deleted_by_display="Ana")
    r = await client.get("/admin/deletion-log", headers=GERMAN)
    assert re.search(r"gelöscht von Ana am \d{2}\.\d{2}\.\d{4} \d{2}:\d{2}", r.text)
    r = await client.get("/admin/deletion-log")
    assert re.search(r"deleted by Ana on \d{4}-\d{2}-\d{2} \d{2}:\d{2}", r.text)


async def test_dashboard_activity_time_is_german(client, project):
    await client.post(f"/projects/{project.id}/threads", data={"title": "Plan"})
    r = await client.get("/", headers=GERMAN)
    assert "(gerade eben)" in r.text


# --- the table is complete -----------------------------------------------------------------------------------------

def _template_texts() -> set[str]:
    texts = set()
    for path in TEMPLATES.rglob("*.html"):
        source = path.read_text()
        texts |= set(re.findall(r'\bt\("((?:[^"\\]|\\.)*)"', source))
        texts |= set(re.findall(r"\bt\('((?:[^'\\]|\\.)*)'", source))
    return texts


def test_every_template_text_has_german():
    texts = _template_texts()
    assert len(texts) > 100                         # the scan really finds them
    assert sorted(t for t in texts if t not in DE) == []


def test_python_side_texts_have_german():
    from assistant.web.errors import HEADINGS
    texts = set(routes._SYSTEM_STEP_LABELS.values()) | set(HEADINGS.values())
    texts |= {routes._location_parts(loc)[0] for loc in ({"page": 1}, {"paragraph": 1}, {"slide": 1}, {"chapter": 1}, {"transcript": True})}
    routes_source = (Path(routes.__file__)).read_text() + (Path(routes.__file__).parent / "auth.py").read_text()
    texts |= set(re.findall(r'HTTPException\(status_code=\d+, detail="([^"]+)"\)', routes_source))
    assert sorted(t for t in texts if t not in DE) == []


def test_placeholders_match():
    fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}
    assert [k for k, v in DE.items() if fields(k) != fields(v)] == []


def test_location_text_in_german():
    assert routes._location_text({"page": 7}, "de") == "Seite 7"
    assert routes._location_text({"page": 7}) == "Page 7"


async def test_other_pages_render_in_german(client, conn, project, storage):
    t = threads_module.create(conn, project.id, title="Chat")
    f = storage.new_file(project.id, path="", name="notes.txt", content=b"hi", origin="upload", mime="text/plain")
    pages = {
        f"/projects/{project.id}/members": "Mitglieder",
        f"/projects/{project.id}/trash": "Papierkorb ist leer.",
        f"/projects/{project.id}/description": "Standardfarbe verwenden",
        f"/threads/{t.id}": "Schreib einfach ...",
        f"/files/{f.id}/versions": "Größe",
        "/dashboard/settings": "Deine Projekte",
    }
    for url, german in pages.items():
        r = await client.get(url, headers=GERMAN)
        assert r.status_code == 200, url
        assert german in r.text, url
