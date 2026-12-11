"""Dry-run chains for five use-case scenarios: FakeLLM/FakeMediaClient, no GPU. The point is NOT whether the results
are good in substance -- the real live runs against the gateway check that -- but whether the tool chain is wired
correctly at all: arguments that depend on an earlier step (file_id, transcript text, image ids for the slideshow)
must be readable from the history, exactly as a real LLM would have to."""
import asyncio
import re

from assistant import jobs as jobs_module
from assistant import threads as threads_module
from assistant.job_runner import JobRunner
from assistant.knowledge import index as index_module
from assistant.llm import FakeLLM, Intent


def _thread(conn, project):
    return threads_module.create(conn, project.id, title="Test")


def _file_id(result_text: str) -> str:
    hit = re.search(r"file_id=(\S+)", result_text)
    assert hit, f"no file_id found in the result text: {result_text!r}"
    return hit.group(1)


async def _until_finished(runner, conn, job_id, timeout=5.0):
    rounds = int(timeout / 0.01)
    for _ in range(rounds):
        job = jobs_module.get(conn, job_id)
        if job.status == "awaiting_confirmation":
            runner.confirm(job_id)
        elif job.status in ("done", "failed"):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not finish in time")


def _mimes(conn, storage, job_id):
    return [storage.get_file(a.file_id).mime for a in jobs_module.list_artifacts(conn, job_id)]


async def test_scenario1_report_chart_style(conn, project, storage, fake_media):
    goal = "Create a report with a chart and stylise the chart artistically"

    def script(history):
        if len(history) == 0:
            return Intent(kind="tool", tool="chart.bar", arguments={
                "title": "Revenue", "categories": ["Jan", "Feb"], "values": [10, 20],
            })
        if len(history) == 1:
            return Intent(kind="tool", tool="document.write", arguments={
                "title": "Report", "content_instruction": "Revenue rose clearly in February.",
            })
        if len(history) == 2:
            chart_id = _file_id(history[0]["result"])
            return Intent(kind="tool", tool="image.edit", arguments={
                "title": "Chart stylised", "file_id": chart_id, "prompt": "watercolour style",
            })
        return Intent(kind="done", summary="Report with stylised chart created")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _until_finished(runner, conn, job.id)

    assert finished.status == "done"
    mimes = _mimes(conn, storage, job.id)
    assert mimes.count("image/png") == 2
    assert "text/markdown" in mimes


async def test_scenario2_voice_note_to_html_statistics_page(conn, project, storage, fake_media):
    source = storage.new_file(
        project.id, path="", name="note.wav", content=b"fake-audio", origin="upload", mime="audio/wav"
    )
    fake_media.stt_answer = "The figures show resource use rising by 15 percent."

    source_file = storage.new_file(
        project.id, path="", name="report.pdf", content=b"x", origin="upload", mime="application/pdf"
    )
    vector = [1.0] + [0.0] * 1023
    index_module.save_chunk(
        conn, source_file.id, ordinal=0, text="Resource use rose by 15 percent in 2020.",
        location={"page": 4}, embedding=vector, embedding_model="bge-m3-Q8_0.gguf",
    )
    fake_media.embed_answer = vector

    goal = "Voice note to text, summary with a question, image, HTML statistics page from the PDF"

    def script(history):
        n = len(history)
        if n == 0:
            return Intent(kind="tool", tool="media.transcribe", arguments={
                "title": "Transcript", "file_id": source.id,
            })
        if n == 1:
            transcript_id = _file_id(history[0]["result"])
            return Intent(kind="tool", tool="text.summarize", arguments={
                "file_id": transcript_id, "question": "What are the key statements?",
            })
        if n == 2:
            return Intent(kind="tool", tool="image.generate", arguments={
                "title": "Illustration", "prompt": "Illustration of resource use",
            })
        if n == 3:
            return Intent(kind="tool", tool="knowledge.search", arguments={
                "question": "resource use percent",
            })
        if n == 4:
            return Intent(kind="tool", tool="table.compute", arguments={
                "data": [{"year": 2020, "increase_percent": 15}],
                "group_by": "decade",
                "operations": ["mean"],
            })
        if n == 5:
            image_id = _file_id(history[2]["result"])
            llm.default = '<html><body><h1>Statistics</h1><img src="{{IMAGE1}}"></body></html>'
            return Intent(kind="tool", tool="document.create_html", arguments={
                "title": "Statistics page",
                "content_instruction": "Statistics page with a heading and the image IMAGE1",
                "images": [{"placeholder": "IMAGE1", "file_id": image_id}],
            })
        return Intent(kind="done", summary="Statistics page created")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _until_finished(runner, conn, job.id)

    assert finished.status == "done"
    mimes = _mimes(conn, storage, job.id)
    assert "text/plain" in mimes  # transcript
    assert "image/png" in mimes  # generated image
    assert "text/html" in mimes  # statistics page

    [html_artifact] = [
        a for a in jobs_module.list_artifacts(conn, job.id) if storage.get_file(a.file_id).mime == "text/html"
    ]
    html_content = storage.read_content(html_artifact.file_id).decode("utf-8")
    assert "{{IMAGE1}}" not in html_content
    assert "data:image/png;base64," in html_content


async def test_scenario3_narrated_summary_of_a_report(conn, project, storage, fake_media):
    source_file = storage.new_file(
        project.id, path="", name="report.pdf", content=b"x", origin="upload", mime="application/pdf"
    )
    vector = [1.0] + [0.0] * 1023
    index_module.save_chunk(
        conn, source_file.id, ordinal=0, text="Degrowth means turning away from the compulsion to grow.",
        location={"page": 1}, embedding=vector, embedding_model="bge-m3-Q8_0.gguf",
    )
    fake_media.embed_answer = vector

    goal = "Summarise the report and read the summary aloud"

    def script(history):
        n = len(history)
        if n == 0:
            return Intent(kind="tool", tool="knowledge.search", arguments={"question": "core thesis"})
        if n == 1:
            # The actual hit text must now be visible in the history -- exactly what is checked here.
            assert "Degrowth" in history[0]["result"]
            return Intent(kind="tool", tool="text.summarize", arguments={
                "text": "Degrowth means turning away from the compulsion to grow.",
                "question": "Core thesis in one sentence",
            })
        if n == 2:
            summary = history[1]["result"]
            return Intent(kind="tool", tool="text.read_aloud", arguments={
                "title": "Summary", "text": summary,
            })
        return Intent(kind="done", summary="Read aloud")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _until_finished(runner, conn, job.id)

    assert finished.status == "done"
    assert "audio/wav" in _mimes(conn, storage, job.id)


async def test_scenario4_html_slideshow_with_images(conn, project, storage, fake_media):
    goal = "Create an HTML slideshow with three images about the water cycle"

    def script(history):
        n = len(history)
        if n < 3:
            return Intent(kind="tool", tool="image.generate", arguments={
                "title": f"Image{n + 1}", "prompt": f"Illustration of step {n + 1} of the water cycle",
            })
        if n == 3:
            image_ids = [_file_id(history[i]["result"]) for i in range(3)]
            html = "<html><body>" + "".join(f'<img src="{{{{IMAGE{i}}}}}">' for i in range(3)) + "</body></html>"
            llm.default = html
            return Intent(kind="tool", tool="document.create_html", arguments={
                "title": "Slideshow",
                "content_instruction": "Slideshow with the three images IMAGE0, IMAGE1, IMAGE2",
                "images": [{"placeholder": f"IMAGE{i}", "file_id": fid} for i, fid in enumerate(image_ids)],
            })
        return Intent(kind="done", summary="Slideshow created")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _until_finished(runner, conn, job.id)

    assert finished.status == "done"
    mimes = _mimes(conn, storage, job.id)
    assert mimes.count("image/png") == 3
    assert "text/html" in mimes
    [html_artifact] = [
        a for a in jobs_module.list_artifacts(conn, job.id) if storage.get_file(a.file_id).mime == "text/html"
    ]
    html_content = storage.read_content(html_artifact.file_id).decode("utf-8")
    assert html_content.count("data:image/png;base64,") == 3


def _real_wav_bytes(duration_s: float = 1.0) -> bytes:
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}", str(path)],
            check=True, capture_output=True,
        )
        return path.read_bytes()


async def test_scenario5_video_slideshow_with_four_images_and_narration(conn, project, storage, fake_media):
    # video.create_slideshow calls the real ffmpeg and so needs an audio file that really decodes, not the generic
    # fake answer of FakeMediaClient.tts_answer (that is no real WAV file).
    fake_media.tts_answer = _real_wav_bytes()
    goal = "Create a short video clip with four images and a narrating voice"

    def script(history):
        n = len(history)
        if n < 4:
            return Intent(kind="tool", tool="image.generate", arguments={
                "title": f"Scene{n + 1}", "prompt": f"Knight and dragon story, scene {n + 1}",
            })
        if n == 4:
            return Intent(kind="tool", tool="text.read_aloud", arguments={
                "title": "Narration", "text": "Once upon a time there was a knight who lost his faith.",
            })
        if n == 5:
            image_ids = [_file_id(history[i]["result"]) for i in range(4)]
            audio_id = _file_id(history[4]["result"])
            return Intent(kind="tool", tool="video.create_slideshow", arguments={
                "title": "Knight and dragon", "image_file_ids": image_ids,
                "audio_file_id": audio_id, "seconds_per_image": 1.5,
            })
        return Intent(kind="done", summary="Video created")

    llm = FakeLLM(intents={goal: script})
    runner = JobRunner(conn, storage, llm, fake_media)
    t = _thread(conn, project)
    job = runner.create(thread_id=t.id, project_id=project.id, goal=goal)
    runner.start(job.id)
    finished = await _until_finished(runner, conn, job.id, timeout=15.0)

    assert finished.status == "done"
    mimes = _mimes(conn, storage, job.id)
    assert mimes.count("image/png") == 4
    assert "audio/wav" in mimes
    assert "video/mp4" in mimes
