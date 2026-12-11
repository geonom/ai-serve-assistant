import pytest

from assistant.tools import registry


async def test_transcribe_stores_transcript_as_txt_artifact(ctx, storage, project, fake_media):
    fake_media.stt_answer = "This is the transcript."
    source = storage.new_file(
        project.id, path="", name="interview.wav", content=b"fake-audio-bytes",
        origin="upload", mime="audio/wav",
    )

    result = await registry.get("media.transcribe").function(
        ctx, title="Interview", file_id=source.id
    )

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "text/plain"
    assert stored.name.endswith(".txt")
    assert storage.read_content(stored.id) == b"This is the transcript."


async def test_transcribe_passes_audio_bytes_of_source_file(ctx, storage, project, fake_media):
    source = storage.new_file(
        project.id, path="", name="a.wav", content=b"original-bytes", origin="upload", mime="audio/wav"
    )

    await registry.get("media.transcribe").function(ctx, title="X", file_id=source.id)

    [(name, arguments)] = fake_media.calls
    assert name == "transcribe"
    assert arguments["audio"] == b"original-bytes"


async def test_transcribe_unknown_file_raises(ctx):
    with pytest.raises(KeyError):
        await registry.get("media.transcribe").function(ctx, title="X", file_id="does-not-exist")


async def test_transcribe_passes_video_directly_without_local_extraction(
    ctx, storage, project, fake_media
):
    # Confirmed live: the gateway sniffs the real byte content itself
    # (ffmpeg via whisperx.load_audio()) -- a local ffmpeg extraction step
    # BEFORE the call has since been needless double work (once locally, once
    # again in the gateway) and was removed. Video bytes now go unchanged
    # straight to STT.
    video = storage.new_file(
        project.id, path="", name="talk.mp4", content=b"raw-mp4-bytes",
        origin="upload", mime="video/mp4",
    )

    await registry.get("media.transcribe").function(ctx, title="Talk", file_id=video.id)

    [(name, arguments)] = fake_media.calls
    assert name == "transcribe"
    assert arguments["audio"] == b"raw-mp4-bytes"


async def test_read_aloud_stores_wav_artifact(ctx, storage, fake_media):
    fake_media.tts_answer = b"RIFF-FAKE-WAV-BYTES"

    result = await registry.get("text.read_aloud").function(
        ctx, title="Announcement", text="Hello world", language="de"
    )

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "audio/wav"
    assert stored.name.endswith(".wav")
    assert storage.read_content(stored.id) == b"RIFF-FAKE-WAV-BYTES"


async def test_read_aloud_passes_text_and_language(ctx, fake_media):
    await registry.get("text.read_aloud").function(ctx, title="X", text="Good day", language="en")

    [(name, arguments)] = fake_media.calls
    assert name == "speak"
    assert arguments["text"] == "Good day"
    assert arguments["language"] == "en"


@pytest.mark.parametrize("text,expected", [
    ("Hello, this is the weather report for today.", "en"),
    ("Guten Morgen, hier ist der Wetterbericht für heute und morgen.", "de"),
    ("Die Sonne scheint.", "de"),
    ("The sun is shining.", "en"),
    ("42", "en"),
])
async def test_read_aloud_without_a_language_guesses_german_or_english(ctx, fake_media, text, expected):
    # The German original always said "de"; the port is for everyone -- without a language the text decides.
    await registry.get("text.read_aloud").function(ctx, title="X", text=text)

    [(_, arguments)] = fake_media.calls
    assert arguments["language"] == expected


async def test_transcribe_with_update_file_id_raises_version(ctx, storage, project, fake_media):
    source = storage.new_file(
        project.id, path="", name="a.wav", content=b"audio-bytes", origin="upload", mime="audio/wav"
    )
    fake_media.stt_answer = "First version"
    first = await registry.get("media.transcribe").function(ctx, title="X", file_id=source.id)

    fake_media.stt_answer = "Second version"
    second = await registry.get("media.transcribe").function(
        ctx, title="X", file_id=source.id, update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    assert storage.read_content(second.artifacts[0].id) == b"Second version"


async def test_read_aloud_with_update_file_id_raises_version(ctx, storage, fake_media):
    fake_media.tts_answer = b"RIFF-FIRST-VERSION"
    first = await registry.get("text.read_aloud").function(ctx, title="Announcement", text="Hello")

    fake_media.tts_answer = b"RIFF-SECOND-VERSION"
    second = await registry.get("text.read_aloud").function(
        ctx, title="Announcement", text="Hello again", update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    assert storage.read_content(second.artifacts[0].id) == b"RIFF-SECOND-VERSION"


def test_audio_tools_are_registered():
    transcribe = registry.get("media.transcribe")
    assert transcribe.role == "editor"
    assert transcribe.writes is True
    assert transcribe.resource == "gpu:stt"

    read_aloud = registry.get("text.read_aloud")
    assert read_aloud.role == "editor"
    assert read_aloud.writes is True
    assert read_aloud.resource == "gpu:tts"
