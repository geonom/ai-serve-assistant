"""Spoken test cases: the owner records short clips on a local page (/voice-cases), each with what was said, what kind
of message it is and what should happen. They become fixed cases for the voice mode and for telling conversation from
jobs -- real speech, pauses and interruptions instead of typed text. Tests: tests/test_voice_cases.py.

Kept in ASSISTANT_DATA/voice_cases/ (this computer only): one audio file per case plus cases.jsonl, one line per case.
Nothing is deleted except a case the owner deletes on the page.
"""
from __future__ import annotations

import json
import re
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from assistant import voice_scripts

KINDS = ("chat", "job", "followup", "interrupt", "other")
LANGUAGES = ("de", "en", "mixed")   # mixed: e.g. German with English code words, or editing an English text in German
AUDIO_TYPES = {          # what browsers record (MediaRecorder: Chrome/Firefox webm or ogg, Safari mp4) and plain files
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_TEXT = 2000
_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


class Refused(ValueError):
    pass


@dataclass(frozen=True)
class VoiceCase:
    id: str
    file: str
    kind: str
    language: str
    said: str
    expected: str
    created: str
    script_id: str = ""    # read from the list (assistant/voice_scripts.py), else a sentence of the owner's own
    heard: str = ""        # what speech recognition made of it (said = what was really said)


def audio_extension(content_type: str | None) -> str:
    base = (content_type or "").split(";")[0].strip().lower()
    if base not in AUDIO_TYPES:
        raise Refused(f"not an audio type this page records: {base or 'none'}")
    return AUDIO_TYPES[base]


class VoiceCaseStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def _index(self) -> Path:
        return self.root / "cases.jsonl"

    def add(self, audio: bytes, content_type: str | None, kind: str, said: str = "", expected: str = "",
            language: str = "de", script_id: str = "", heard: str = "",
            now: datetime | None = None) -> VoiceCase:
        ext = audio_extension(content_type)
        if not audio:
            raise Refused("the recording is empty")
        if len(audio) > MAX_AUDIO_BYTES:
            raise Refused("the recording is larger than 20 MB")
        if kind not in KINDS:
            raise Refused(f"unknown kind: {kind}")
        if language not in LANGUAGES:
            raise Refused(f"unknown language: {language}")
        if script_id and script_id not in voice_scripts.BY_ID:
            raise Refused(f"unknown sentence: {script_id}")
        now = now or datetime.now(timezone.utc)
        case_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        case = VoiceCase(id=case_id, file=f"{case_id}.{ext}", kind=kind, language=language,
                         said=said.strip()[:MAX_TEXT],
                         expected=expected.strip()[:MAX_TEXT], created=now.isoformat(timespec="seconds"),
                         script_id=script_id, heard=heard.strip()[:MAX_TEXT])
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / case.file).write_bytes(audio)
        with self._index.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")
        return case

    def all(self) -> list[VoiceCase]:
        if not self._index.exists():
            return []
        cases = []
        for line in self._index.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(VoiceCase(**json.loads(line)))
        return cases

    def next_script(self, after: str | None = None) -> "voice_scripts.Script | None":
        """The next sentence of the list not yet recorded (after `after`, when skipping); None when all are done."""
        done = {c.script_id for c in self.all()}
        order = list(voice_scripts.SCRIPTS)
        start = order.index(voice_scripts.BY_ID[after]) + 1 if after in voice_scripts.BY_ID else 0
        for s in order[start:] + order[:start]:
            if s.id not in done and s.id != after:
                return s
        return None

    def get(self, case_id: str) -> VoiceCase | None:
        if not _ID.match(case_id or ""):
            return None
        return next((c for c in self.all() if c.id == case_id), None)

    def audio_path(self, case: VoiceCase) -> Path:
        return self.root / case.file

    def delete(self, case_id: str) -> bool:
        """Only when the owner deletes this one case on the page."""
        case = self.get(case_id)
        if case is None:
            return False
        rest = [c for c in self.all() if c.id != case_id]
        tmp = self._index.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in rest), encoding="utf-8")
        tmp.replace(self._index)
        self.audio_path(case).unlink(missing_ok=True)
        return True
