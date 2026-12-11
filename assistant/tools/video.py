"""video.create_slideshow: puts a slideshow together from several pictures with crossfades, optionally with an
underlying audio track (e.g. speech output from text.read_aloud). Runs completely locally through ffmpeg -- there
is no video model in the gateway (checked live, see /api/comfyui/workflows). Pattern: write the inputs into a temp
directory, run one ffmpeg command, read the result bytes back."""
import subprocess
import tempfile
from pathlib import Path

from assistant.tools.registry import Context, Result, tool

_MAX_CROSSFADE_S = 0.5
_TARGET_WIDTH = 1024
_TARGET_HEIGHT = 1024


def _audio_duration_s(path: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(output.stdout.strip())


def _build_slideshow(
    images: list[bytes],
    audio: bytes | None,
    seconds_per_image: float,
    per_image_audio: list[bytes | None] | None = None,
) -> bytes:
    if len(images) < 2:
        raise ValueError("A slideshow needs at least two pictures")
    if per_image_audio is not None and len(per_image_audio) != len(images):
        raise ValueError("per_image_audio must have exactly as many entries as pictures")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        n = len(images)

        image_paths = []
        for i, data in enumerate(images):
            path = tmp_path / f"image{i}.png"
            path.write_bytes(data)
            image_paths.append(path)

        command = ["ffmpeg", "-y"]

        if per_image_audio is not None:
            # Every picture gets its own voice-over (e.g. one text.read_aloud
            # line per scene) -- display duration AND content are thereby
            # exactly in sync per picture, not just averaged over the total
            # length. Pictures without their own track (None) fall back to
            # seconds_per_image with silence. Determine the durations first
            # (and write the audio files out on the way) before the picture and
            # audio inputs are appended in fixed order -- pictures already need
            # their duration for "-t".
            durations = []
            audio_paths: list[Path | None] = []
            for i, piece in enumerate(per_image_audio):
                if piece is not None:
                    a_path = tmp_path / f"sound{i}.wav"
                    a_path.write_bytes(piece)
                    durations.append(_audio_duration_s(a_path))
                    audio_paths.append(a_path)
                else:
                    durations.append(seconds_per_image)
                    audio_paths.append(None)

            for path, duration in zip(image_paths, durations):
                command += ["-loop", "1", "-t", str(duration), "-i", str(path)]

            audio_input_indices = []
            for i, (a_path, duration) in enumerate(zip(audio_paths, durations)):
                if a_path is not None:
                    command += ["-i", str(a_path)]
                else:
                    command += ["-f", "lavfi", "-t", str(duration),
                                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
                audio_input_indices.append(n + i)
        else:
            audio_path = None
            if audio is not None:
                audio_path = tmp_path / "audio.wav"
                audio_path.write_bytes(audio)
                # The narration sets the pace, not the seconds_per_image the
                # model estimated -- otherwise two failure modes: chosen too
                # short and -shortest cuts later pictures off completely (found
                # live), or chosen too long and the last picture stands still
                # for minutes after the narration ended. (N-1)*fade evens out
                # the overlap from the crossfades, so the full picture sequence
                # fills the audio length exactly.
                audio_duration = _audio_duration_s(audio_path)
                seconds_per_image = (audio_duration + (n - 1) * _MAX_CROSSFADE_S) / n
            durations = [seconds_per_image] * n
            for path in image_paths:
                command += ["-loop", "1", "-t", str(seconds_per_image), "-i", str(path)]
            audio_index = None
            if audio_path is not None:
                audio_index = n
                command += ["-i", str(audio_path)]

        fade = min(_MAX_CROSSFADE_S, min(durations) / 2)

        # xfade needs the same, even resolution for all inputs (otherwise the
        # crossfade fails or libx264 refuses odd widths/heights) -- but pictures
        # don't come in with a guaranteed uniform size (e.g. generated mixed
        # with uploaded photos). So every picture is first scaled to a shared
        # target size and fitted in centred (letterboxing) before fading.
        filter_parts = [
            f"[{i}:v]scale={_TARGET_WIDTH}:{_TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={_TARGET_WIDTH}:{_TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1[s{i}]"
            for i in range(n)
        ]
        last = "[s0]"
        cum = durations[0]
        for i in range(1, n):
            offset = cum - i * fade
            target = "[vout]" if i == n - 1 else f"[v{i}]"
            filter_parts.append(
                f"{last}[s{i}]xfade=transition=fade:duration={fade}:offset={offset}{target}"
            )
            last = target
            cum += durations[i]

        if per_image_audio is not None:
            for i, idx in enumerate(audio_input_indices):
                filter_parts.append(
                    f"[{idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:"
                    f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
                )
            last_a = "[a0]"
            for i in range(1, n):
                target_a = "[aout]" if i == n - 1 else f"[ao{i}]"
                filter_parts.append(f"{last_a}[a{i}]acrossfade=d={fade}:c1=tri:c2=tri{target_a}")
                last_a = target_a

        command += ["-filter_complex", ";".join(filter_parts), "-map", "[vout]"]

        if per_image_audio is not None:
            command += ["-map", "[aout]", "-c:a", "aac"]
        elif audio_index is not None:
            # No -shortest needed: seconds_per_image is already computed above
            # so that the picture sequence fills the audio length.
            command += ["-map", f"{audio_index}:a", "-c:a", "aac"]

        output_path = tmp_path / "output.mp4"
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)]

        subprocess.run(command, check=True, capture_output=True)
        return output_path.read_bytes()


@tool(
    name="video.create_slideshow",
    description=(
        "Puts several pictures together with crossfades into a video slideshow. For a "
        "picture story with spoken narration (e.g. one image.generate + text.read_aloud "
        "per scene): pass audio_file_ids with EXACTLY as many entries as image_file_ids "
        "(same order) -- every picture is then shown exactly as long as "
        "its own voice-over lasts, picture and spoken content stay in sync. For "
        "one continuous sound track over the whole slideshow (e.g. music or an already "
        "continuous narration): pass audio_file_id (single) instead -- its "
        "length then automatically determines the evenly distributed display time per picture. "
        "seconds_per_image is only used without any audio track. To update a slideshow created "
        "EARLIER BY YOU with this tool (never an uploaded one!), "
        "additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "image_file_ids": {"type": "array", "items": {"type": "string"}},
            "audio_file_id": {
                "type": "string",
                "description": "One continuous sound track for the whole slideshow. Don't use together with audio_file_ids.",
            },
            "audio_file_ids": {
                "type": "array",
                "items": {"type": ["string", "null"]},
                "description": (
                    "One voice-over per picture, same order and length as "
                    "image_file_ids; null for a picture without its own voice-over (falls back to "
                    "seconds_per_image with silence). Not together with audio_file_id."
                ),
            },
            "seconds_per_image": {
                "type": "number",
                "description": "Only relevant entirely without audio, or as the silence fallback in audio_file_ids.",
            },
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "image_file_ids"],
    },
    role="editor",
    writes=True,
    resource="none",
    duration_s=20,
    label="Create slideshow",
    history="Creating video slideshow …",
)
def create_slideshow(
    ctx: Context,
    title: str,
    image_file_ids: list[str],
    audio_file_id: str | None = None,
    audio_file_ids: list[str | None] | None = None,
    seconds_per_image: float = 3.0,
    update_file_id: str | None = None,
) -> Result:
    if audio_file_id and audio_file_ids:
        raise ValueError("Don't give audio_file_id and audio_file_ids at the same time")
    images = [ctx.storage.read_content(fid) for fid in image_file_ids]
    audio = ctx.storage.read_content(audio_file_id) if audio_file_id else None
    per_image_audio = (
        [ctx.storage.read_content(fid) if fid else None for fid in audio_file_ids]
        if audio_file_ids is not None
        else None
    )
    video = _build_slideshow(images, audio, seconds_per_image, per_image_audio)

    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=video, mime="video/mp4")
        summary = f'Video slideshow "{title}" updated'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".mp4"),
            content=video,
            origin="generated",
            mime="video/mp4",
        )
        summary = f'Video slideshow "{title}" created'
    return Result(artifacts=[stored], summary=summary)
