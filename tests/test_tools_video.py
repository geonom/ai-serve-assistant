import subprocess

import pytest

from assistant.tools import registry


def _png_bytes(color: str = "red", figsize=(2, 2)) -> bytes:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor(color)
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def _wav_bytes(duration_s: float = 1.0) -> bytes:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}", str(path)],
            check=True, capture_output=True,
        )
        return path.read_bytes()


def _streams(video_bytes: bytes) -> list[str]:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video.mp4"
        path.write_bytes(video_bytes)
        output = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True, text=True,
        )
        return output.stdout.split()


def _duration_s(video_bytes: bytes) -> float:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video.mp4"
        path.write_bytes(video_bytes)
        output = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True, text=True,
        )
        return float(output.stdout.strip())


def _frame_color(video_bytes: bytes, time_s: float) -> tuple[float, float, float]:
    import tempfile
    from pathlib import Path

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / "video.mp4"
        video_path.write_bytes(video_bytes)
        frame_path = Path(tmp) / "frame.png"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", str(time_s), "-i", str(video_path),
             "-frames:v", "1", str(frame_path)],
            check=True, capture_output=True,
        )
        picture = Image.open(frame_path).convert("RGB")
        pixels = list(picture.getdata())
        n = len(pixels)
        return (
            sum(p[0] for p in pixels) / n,
            sum(p[1] for p in pixels) / n,
            sum(p[2] for p in pixels) / n,
        )


def _pictures(storage, project, colors):
    return [
        storage.new_file(project.id, path="", name=f"b{i}.png", content=_png_bytes(c), origin="generated", mime="image/png")
        for i, c in enumerate(colors)
    ]


async def test_create_slideshow_returns_valid_mp4_without_audio(ctx, storage, project):
    pictures = _pictures(storage, project, ["red", "green", "blue"])

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures], seconds_per_image=1.0,
    )

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "video/mp4"
    assert stored.name.endswith(".mp4")
    content = storage.read_content(stored.id)
    assert b"ftyp" in content[:32]
    assert _streams(content) == ["video"]


async def test_create_slideshow_with_audio_mixes_in_sound_track(ctx, storage, project):
    pictures = _pictures(storage, project, ["red", "green"])
    audio = storage.new_file(
        project.id, path="", name="sound.wav", content=_wav_bytes(2.0), origin="generated", mime="audio/wav"
    )

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures],
        audio_file_id=audio.id, seconds_per_image=1.5,
    )

    content = storage.read_content(result.artifacts[0].id)
    assert _streams(content) == ["video", "audio"]


async def test_create_slideshow_with_differently_sized_and_tiny_pictures(ctx, storage, project):
    # xfade needs the same, even resolution for all inputs -- without
    # normalising, ffmpeg fails on odd/mixed picture sizes (found live: a
    # 1x1-pixel fake picture made libx264 abort with "width not divisible
    # by 2").
    tiny = storage.new_file(
        project.id, path="", name="tiny.png", content=_png_bytes("red", figsize=(0.05, 0.05)),
        origin="generated", mime="image/png",
    )
    large = storage.new_file(
        project.id, path="", name="large.png", content=_png_bytes("blue", figsize=(5, 3)),
        origin="generated", mime="image/png",
    )

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[tiny.id, large.id], seconds_per_image=1.0,
    )

    content = storage.read_content(result.artifacts[0].id)
    assert b"ftyp" in content[:32]
    assert _streams(content) == ["video"]


async def test_create_slideshow_sets_display_time_by_audio_length(ctx, storage, project):
    # Found live: with a fixed seconds_per_image and -shortest the video was
    # cut to the (shorter) audio track before the last picture even came up --
    # the narration was over, the last scene picture never appeared. Now the
    # actual audio length determines the display time, independent of the
    # (deliberately far too short) seconds_per_image value here.
    pictures = _pictures(storage, project, ["red", "green", "blue"])
    audio_duration = 6.0
    audio = storage.new_file(
        project.id, path="", name="sound.wav", content=_wav_bytes(audio_duration), origin="generated", mime="audio/wav"
    )

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures],
        audio_file_id=audio.id, seconds_per_image=0.1,
    )

    content = storage.read_content(result.artifacts[0].id)
    assert _duration_s(content) == pytest.approx(audio_duration, abs=0.3)
    # the last picture (blue) must actually be visible shortly before the end
    # of the video, not cut off by -shortest
    r, g, b = _frame_color(content, audio_duration - 0.3)
    assert b > r and b > g


async def test_create_slideshow_with_per_image_audio_syncs_content_and_duration(ctx, storage, project):
    # Suggested by a user: instead of one narration spread over the whole
    # slideshow, optionally one voice-over per picture -- then every picture
    # sets its own display time from its own sound track, so content and
    # picture necessarily stay in sync (not just the total length).
    pictures = _pictures(storage, project, ["red", "green", "blue"])
    sounds = [
        storage.new_file(
            project.id, path="", name=f"t{i}.wav", content=_wav_bytes(d), origin="generated", mime="audio/wav"
        )
        for i, d in enumerate([1.0, 4.0, 2.0])
    ]

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures],
        audio_file_ids=[s.id for s in sounds],
    )

    content = storage.read_content(result.artifacts[0].id)
    assert _streams(content) == ["video", "audio"]
    # 1.0 + 4.0 + 2.0 = 7.0 s of raw pictures, minus two crossfades of 0.5 s
    assert _duration_s(content) == pytest.approx(6.0, abs=0.3)
    # the third, blue picture (2.0 s voice-over) must be visible at the end
    r, g, b = _frame_color(content, 5.7)
    assert b > r and b > g


async def test_create_slideshow_per_image_audio_allows_silent_gaps(ctx, storage, project):
    pictures = _pictures(storage, project, ["red", "green"])
    sound = storage.new_file(
        project.id, path="", name="t0.wav", content=_wav_bytes(2.0), origin="generated", mime="audio/wav"
    )

    result = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures],
        audio_file_ids=[sound.id, None], seconds_per_image=1.5,
    )

    content = storage.read_content(result.artifacts[0].id)
    assert _streams(content) == ["video", "audio"]
    # 2.0 s (sound) + 1.5 s (silence fallback) - 0.5 s crossfade
    assert _duration_s(content) == pytest.approx(3.0, abs=0.3)


async def test_create_slideshow_refuses_audio_file_id_and_ids_together(ctx, storage, project):
    pictures = _pictures(storage, project, ["red", "green"])
    audio = storage.new_file(
        project.id, path="", name="a.wav", content=_wav_bytes(1.0), origin="generated", mime="audio/wav"
    )

    with pytest.raises(ValueError):
        registry.get("video.create_slideshow").function(
            ctx, title="Slideshow", image_file_ids=[p.id for p in pictures],
            audio_file_id=audio.id, audio_file_ids=[audio.id, audio.id],
        )


async def test_create_slideshow_raises_with_fewer_than_two_pictures(ctx, storage, project):
    picture = storage.new_file(
        project.id, path="", name="b.png", content=_png_bytes(), origin="generated", mime="image/png"
    )

    with pytest.raises(ValueError):
        registry.get("video.create_slideshow").function(ctx, title="X", image_file_ids=[picture.id])


def test_create_slideshow_is_registered_and_writing():
    d = registry.get("video.create_slideshow")
    assert d.role == "editor"
    assert d.writes is True


def test_create_slideshow_with_update_file_id_raises_version(ctx, storage, project):
    pictures = _pictures(storage, project, ["red", "green"])
    first = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in pictures], seconds_per_image=1.0,
    )

    second = registry.get("video.create_slideshow").function(
        ctx, title="Slideshow", image_file_ids=[p.id for p in reversed(pictures)], seconds_per_image=1.0,
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
