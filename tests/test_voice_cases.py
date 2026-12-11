"""Spoken test cases (assistant/voice_cases.py, the page /voice-cases): recorded locally, kept with what was said, the
kind of message and what should happen."""
import json
from datetime import datetime, timezone

import pytest

from assistant.voice_cases import Refused, VoiceCaseStore, audio_extension

NOW = datetime(2026, 12, 11, 20, 15, 0, tzinfo=timezone.utc)


def test_a_case_is_kept_with_its_audio_and_one_line(tmp_path):
    store = VoiceCaseStore(tmp_path)
    case = store.add(b"RIFF....", "audio/webm;codecs=opus", "chat", said=" Hallo! ", expected="plaudern", now=NOW)

    assert case.id.startswith("20261211-201500-") and case.file == case.id + ".webm"
    assert (tmp_path / case.file).read_bytes() == b"RIFF...."
    [line] = (tmp_path / "cases.jsonl").read_text().splitlines()
    assert json.loads(line)["said"] == "Hallo!"
    assert store.all() == [case] and store.get(case.id) == case


@pytest.mark.parametrize("content_type,ext", [("audio/ogg", "ogg"), ("audio/mp4", "m4a"), ("audio/wav", "wav")])
def test_browser_audio_types(content_type, ext):
    assert audio_extension(content_type) == ext


@pytest.mark.parametrize("content_type", ["text/html", "application/octet-stream", None, "video/webm"])
def test_other_types_are_refused(content_type):
    with pytest.raises(Refused):
        audio_extension(content_type)


def test_empty_too_large_and_unknown_kinds_are_refused(tmp_path):
    store = VoiceCaseStore(tmp_path)
    with pytest.raises(Refused):
        store.add(b"", "audio/webm", "chat")
    with pytest.raises(Refused):
        store.add(b"x" * (20 * 1024 * 1024 + 1), "audio/webm", "chat")
    with pytest.raises(Refused):
        store.add(b"x", "audio/webm", "something")
    with pytest.raises(Refused):
        store.add(b"x", "audio/webm", "chat", language="fr")
    assert store.all() == []


def test_ids_from_outside_never_name_other_files(tmp_path):
    store = VoiceCaseStore(tmp_path)
    store.add(b"x", "audio/webm", "chat", now=NOW)
    for bad in ("../cases", "cases.jsonl", "", "20261211-201500-zzzzzz"):
        assert store.get(bad) is None
        assert store.delete(bad) is False


def test_deleting_one_case_keeps_the_others(tmp_path):
    store = VoiceCaseStore(tmp_path)
    a = store.add(b"a", "audio/webm", "chat", now=NOW)
    b = store.add(b"b", "audio/webm", "job", now=NOW)

    assert store.delete(a.id)

    assert store.all() == [b]
    assert not (tmp_path / a.file).exists() and (tmp_path / b.file).exists()


async def test_the_page_records_transcribes_and_lists(client, fake_media, app, tmp_path):
    app.state.voice_cases = VoiceCaseStore(tmp_path)
    fake_media.stt_answer = "Mach mir ein Bild von einem Leuchtturm."

    page = await client.get("/voice-cases")
    assert page.status_code == 200 and "/static/voice_cases.js" in page.text

    heard = await client.post("/voice-cases/transcribe", files={"audio": ("a.webm", b"OggS", "audio/webm")})
    assert heard.json() == {"text": "Mach mir ein Bild von einem Leuchtturm."}

    saved = await client.post("/voice-cases", files={"audio": ("a.webm", b"OggS", "audio/webm")},
                              data={"kind": "job", "language": "mixed", "said": heard.json()["text"],
                                    "expected": "image.generate"})
    assert saved.status_code == 200
    [case] = app.state.voice_cases.all()
    assert case.kind == "job" and case.expected == "image.generate" and case.language == "mixed"
    assert "Leuchtturm" in (await client.get("/voice-cases")).text

    audio = await client.get(f"/voice-cases/{case.id}/audio")
    assert audio.content == b"OggS" and audio.headers["content-type"].startswith("audio/webm")

    refused = await client.post("/voice-cases", files={"audio": ("a.html", b"<html>", "text/html")},
                                data={"kind": "job"})
    assert refused.status_code == 400

    assert (await client.post(f"/voice-cases/{case.id}/delete")).status_code == 200
    assert app.state.voice_cases.all() == []


def test_the_list_offers_the_next_sentence_not_yet_recorded_and_skips(tmp_path):
    from assistant.voice_scripts import SCRIPTS
    store = VoiceCaseStore(tmp_path)
    first, second, third = SCRIPTS[0], SCRIPTS[1], SCRIPTS[2]
    assert store.next_script() == first
    store.add(b"x", "audio/webm", first.kind, said=first.text, language=first.language, script_id=first.id,
              heard="Hallo, wie geht's dir heute")
    assert store.next_script() == second
    assert store.next_script(after=second.id) == third
    assert store.all()[0].heard.startswith("Hallo")
    with pytest.raises(Refused):
        store.add(b"x", "audio/webm", "chat", script_id="no-such-sentence")


def test_every_sentence_is_well_formed():
    from assistant.voice_cases import KINDS, LANGUAGES
    from assistant.voice_scripts import SCRIPTS
    assert len({s.id for s in SCRIPTS}) == len(SCRIPTS)
    assert all(s.kind in KINDS and s.language in LANGUAGES and s.text and s.expected for s in SCRIPTS)
    assert {s.language for s in SCRIPTS} == {"de", "en", "mixed"}


async def test_the_page_shows_the_sentence_to_read(client, app, tmp_path):
    from assistant.voice_scripts import SCRIPTS
    app.state.voice_cases = VoiceCaseStore(tmp_path)
    from markupsafe import escape
    page = await client.get("/voice-cases")
    assert str(escape(SCRIPTS[0].text)) in page.text and f"?after={SCRIPTS[0].id}" in page.text
    assert str(escape(SCRIPTS[1].text)) in (await client.get(f"/voice-cases?after={SCRIPTS[0].id}")).text
    assert str(escape(SCRIPTS[0].text)) not in (await client.get("/voice-cases?free=1")).text
