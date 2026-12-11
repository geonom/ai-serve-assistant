"""Audio tools: STT (WhisperX) and TTS (OmniVoice) -- media.transcribe / text.read_aloud. Both GPU-bound, hence
async -- see job_runner.py.

media.transcribe also takes video files. Originally the audio was extracted locally with ffmpeg before the bare
audio track went to /api/stt/transcribe ("video deliberately not in the gateway"). Confirmed live against the
gateway's router source (ai-serve backend/routers/media.py): the gateway sniffs the real byte content itself --
whisperx.load_audio() runs through ffmpeg internally and doesn't rely on the file extension, so it decodes raw video
containers directly too. The local extraction was therefore needless double work (ffmpeg ran twice: once here, once
again in the gateway) -- removed; raw data now goes unchanged straight to ctx.media.transcribe()."""
import re

from assistant.tools.registry import Context, Result, tool


@tool(
    name="media.transcribe",
    description=(
        "Transcribes an existing audio or video file in the project to text. To update a "
        "transcript created EARLIER BY YOU with this tool (never an "
        "uploaded one!), additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "file_id": {"type": "string"},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "file_id"],
    },
    role="editor",
    writes=True,
    resource="gpu:stt",
    duration_s=30,
    label="Transcribe audio",
    history="Transcribing audio …",
)
async def transcribe(
    ctx: Context, title: str, file_id: str, update_file_id: str | None = None
) -> Result:
    raw = ctx.storage.read_content(file_id)
    transcript = await ctx.media.transcribe(raw)
    content = transcript.encode("utf-8")
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=content, mime="text/plain")
        summary = f'Transcript "{title}" updated'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".txt"),
            content=content,
            origin="generated",
            mime="text/plain",
        )
        summary = f'Transcript "{title}" created'
    return Result(artifacts=[stored], summary=summary)


_GERMAN = {"der", "die", "das", "und", "ist", "nicht", "ich", "du", "wir", "ein", "eine", "mit", "für", "auf",
           "zu", "den", "dem", "von", "sie", "es", "hier", "heute", "auch", "aus", "bei", "wie", "noch", "scheint"}
_ENGLISH = {"the", "and", "is", "not", "you", "we", "a", "an", "with", "for", "on", "to", "of", "it", "this",
            "that", "are", "here", "today", "from", "at", "be", "in"}


def guess_language(text: str) -> str:
    """German or English, when the model gave no language: by common words (umlauts/ß count for German); ties and
    texts without words -> English."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    german = sum(w in _GERMAN for w in words) + 2 * len(re.findall(r"[äöüß]", text.lower()))
    english = sum(w in _ENGLISH for w in words)
    return "de" if german > english else "en"


@tool(
    name="text.read_aloud",
    description=(
        "Reads a text aloud and stores the result as an audio file. To update a speech output "
        "created EARLIER BY YOU with this tool (never an "
        "uploaded one!), additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "text": {"type": "string"},
            "language": {"type": "string", "description": "the text's language code, e.g. en, de, fr"},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "text"],
    },
    role="editor",
    writes=True,
    resource="gpu:tts",
    duration_s=15,
    label="Read text aloud",
    history="Creating speech output …",
)
async def read_aloud(
    ctx: Context, title: str, text: str, language: str | None = None,
    update_file_id: str | None = None,
) -> Result:
    audio = await ctx.media.speak(text, language=language or guess_language(text))
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=audio, mime="audio/wav")
        summary = f'"{title}" read aloud again'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".wav"),
            content=audio,
            origin="generated",
            mime="audio/wav",
        )
        summary = f'"{title}" read aloud'
    return Result(artifacts=[stored], summary=summary)
