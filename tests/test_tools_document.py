import base64

import pytest

from assistant.tools import registry
from assistant.tools.document import _strip_code_block


def test_strip_code_block_removes_triple_backticks_with_language_tag():
    text = "```html\n<p>Hello</p>\n```"
    assert _strip_code_block(text) == "<p>Hello</p>"


def test_strip_code_block_leaves_text_without_code_block_unchanged():
    assert _strip_code_block("Plain text.") == "Plain text."


async def test_write_saves_markdown_artifact(ctx, storage, fake_llm):
    fake_llm.default = "# Overview\n\nA test document."

    result = await registry.get("document.write").function(
        ctx, title="Overview", content_instruction="Short overview of the project."
    )

    assert len(result.artifacts) == 1
    file = result.artifacts[0]
    assert file.mime == "text/markdown"
    assert file.name.endswith(".md")
    assert storage.read_content(file.id) == "# Overview\n\nA test document.".encode("utf-8")


async def test_write_puts_title_and_instruction_into_prompt(ctx, fake_llm):
    await registry.get("document.write").function(
        ctx, title="Report", content_instruction="Summarise the quarterly figures."
    )

    [history] = fake_llm.calls
    content = history[-1]["content"]
    assert "Report" in content
    assert "Summarise the quarterly figures." in content


async def test_write_strips_code_block_wrapper(ctx, storage, fake_llm):
    fake_llm.default = "```markdown\n# Title\n\nText.\n```"

    result = await registry.get("document.write").function(
        ctx, title="Report", content_instruction="Text"
    )

    content = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "```" not in content
    assert content == "# Title\n\nText."


async def test_write_appends_data_grounding_from_source_step_ordinals(ctx, fake_llm):
    # Found live: a vague content_instruction ("refer to the data") gave the
    # sub-call nothing concrete to reproduce -- it invented plausible-sounding
    # but wrong numbers. source_step_ordinals appends the exact values of an
    # earlier step to the prompt.
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 3, "tool": "table.compare", "data": [{"difference": 1.3}, {"difference": 2.2}]},
        ],
    )

    await registry.get("document.write").function(
        ctx_with_source, title="Report", content_instruction="Summarise the differences.",
        source_step_ordinals=[3],
    )

    [history] = fake_llm.calls
    content = history[-1]["content"]
    assert '"difference": 1.3' in content
    assert '"difference": 2.2' in content


async def test_write_raises_when_source_step_ordinal_not_found(ctx, fake_llm):
    import dataclasses

    ctx_without_source = dataclasses.replace(ctx, previous_results=[])

    with pytest.raises(ValueError, match="ordinal=3") as exc_info:
        await registry.get("document.write").function(
            ctx_without_source, title="Report", content_instruction="Text", source_step_ordinals=[3],
        )
    # Found live: a follow-up message in the same chat, but a NEW job, kept
    # trying (up to 3 times, sometimes ending in a stagnation pause) to
    # reference ordinals from the PREVIOUS job -- the generic error message
    # gave no hint that ordinals count anew per job, let alone what to do
    # instead. The message must now say so explicitly AND name an
    # alternative.
    text = str(exc_info.value).lower()
    assert "per job" in text
    assert "earlier" in text


async def test_write_two_documents_with_the_same_title_do_not_collide(ctx, fake_llm):
    a = await registry.get("document.write").function(
        ctx, title="Report", content_instruction="First draft"
    )
    b = await registry.get("document.write").function(
        ctx, title="Report", content_instruction="Second draft"
    )

    assert a.artifacts[0].id != b.artifacts[0].id


def test_is_registered_and_writes():
    d = registry.get("document.write")
    assert d.role == "editor"
    assert d.writes is True
    assert d.resource == "gpu:chat"


async def test_write_with_update_file_id_raises_version(ctx, storage, fake_llm):
    fake_llm.default = "First draft"
    first = await registry.get("document.write").function(
        ctx, title="Report", content_instruction="First draft"
    )

    fake_llm.default = "Second draft"
    second = await registry.get("document.write").function(
        ctx, title="Report", content_instruction="Second draft",
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    assert storage.read_content(second.artifacts[0].id) == b"Second draft"


def _png_bytes() -> bytes:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


async def test_create_pdf_saves_multi_page_pdf_artifact(ctx, storage, fake_llm):
    result = await registry.get("document.create_pdf").function(
        ctx,
        title="Bedtime story",
        pages=[{"content_instruction": "Page one"}, {"content_instruction": "Page two"}],
    )

    assert len(result.artifacts) == 1
    file = result.artifacts[0]
    assert file.mime == "application/pdf"
    assert file.name.endswith(".pdf")
    content = storage.read_content(file.id)
    assert content.startswith(b"%PDF")


async def test_create_pdf_with_images_per_page(ctx, storage, project, fake_llm):
    image = storage.new_file(
        project.id, path="", name="image.png", content=_png_bytes(), origin="generated", mime="image/png"
    )

    result = await registry.get("document.create_pdf").function(
        ctx,
        title="With image",
        pages=[{"content_instruction": "Page with image", "image_file_id": image.id}],
    )

    file = result.artifacts[0]
    assert storage.read_content(file.id).startswith(b"%PDF")


def test_create_pdf_is_registered_and_writes():
    d = registry.get("document.create_pdf")
    assert d.role == "editor"
    assert d.writes is True
    assert d.resource == "gpu:chat"


async def test_create_pdf_with_update_file_id_raises_version(ctx, storage, fake_llm):
    first = await registry.get("document.create_pdf").function(
        ctx, title="Story", pages=[{"content_instruction": "Page one"}],
    )

    second = await registry.get("document.create_pdf").function(
        ctx, title="Story",
        pages=[{"content_instruction": "Page one"}, {"content_instruction": "Page two"}],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


async def test_create_pdf_calls_llm_once_per_page(ctx, fake_llm):
    await registry.get("document.create_pdf").function(
        ctx, title="Story",
        pages=[{"content_instruction": "First page"}, {"content_instruction": "Second page"}],
    )

    assert len(fake_llm.calls) == 2
    first_instruction = fake_llm.calls[0][-1]["content"]
    second_instruction = fake_llm.calls[1][-1]["content"]
    assert "First page" in first_instruction
    assert "Second page" in second_instruction


async def test_create_pdf_appends_data_grounding_to_every_page(ctx, fake_llm):
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 2, "tool": "table.compare", "data": {"difference": 1.3}},
        ],
    )

    await registry.get("document.create_pdf").function(
        ctx_with_source, title="Report",
        pages=[{"content_instruction": "First page"}, {"content_instruction": "Second page"}],
        source_step_ordinals=[2],
    )

    assert len(fake_llm.calls) == 2
    for history in fake_llm.calls:
        assert '"difference": 1.3' in history[-1]["content"]


async def test_create_pdf_accepts_source_step_ordinals_per_page_too(ctx, fake_llm):
    # Found live: the model set source_step_ordinals PER PAGE on its own
    # initiative (like image_file_id, which always was per page) instead of
    # at document level -- quite a sensible idea (not every page needs the
    # same grounding), but create_pdf only read the value at document level,
    # the per-page value was silently ignored. The report thus ended up
    # without a single concrete number.
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 2, "tool": "table.compare", "data": {"difference": 1.3}},
        ],
    )

    await registry.get("document.create_pdf").function(
        ctx_with_source, title="Report",
        pages=[
            {"content_instruction": "Introduction without numbers"},
            {"content_instruction": "Details", "source_step_ordinals": [2]},
        ],
    )

    assert len(fake_llm.calls) == 2
    assert '"difference": 1.3' not in fake_llm.calls[0][-1]["content"]
    assert '"difference": 1.3' in fake_llm.calls[1][-1]["content"]


async def test_create_html_saves_html_artifact(ctx, storage, fake_llm):
    fake_llm.default = "<html><body><h1>Report</h1></body></html>"

    result = await registry.get("document.create_html").function(
        ctx, title="Report", content_instruction="Short report with a heading."
    )

    assert len(result.artifacts) == 1
    file = result.artifacts[0]
    assert file.mime == "text/html"
    assert file.name.endswith(".html")
    assert storage.read_content(file.id) == b"<html><body><h1>Report</h1></body></html>"


async def test_create_html_puts_title_and_instruction_into_prompt(ctx, fake_llm):
    await registry.get("document.create_html").function(
        ctx, title="France", content_instruction="Short introduction with the four images."
    )

    [history] = fake_llm.calls
    content = history[-1]["content"]
    assert "France" in content
    assert "Short introduction with the four images." in content


async def test_create_html_appends_data_grounding_from_source_step_ordinals(ctx, fake_llm):
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 1, "tool": "table.compute", "data": [{"year": 2025, "value": 10.1}]},
        ],
    )

    await registry.get("document.create_html").function(
        ctx_with_source, title="Report", content_instruction="Show the values.",
        source_step_ordinals=[1],
    )

    [history] = fake_llm.calls
    assert '"value": 10.1' in history[-1]["content"]


async def test_create_html_embeds_images_as_data_uri(ctx, storage, project, fake_llm):
    image = storage.new_file(
        project.id, path="", name="chart.png", content=b"\x89PNGfakebytes",
        origin="generated", mime="image/png",
    )
    fake_llm.default = '<img src="{{IMAGE1}}">'

    result = await registry.get("document.create_html").function(
        ctx, title="Page", content_instruction="Show an image.",
        images=[{"placeholder": "IMAGE1", "file_id": image.id}],
    )

    content = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "{{IMAGE1}}" not in content
    assert "data:image/png;base64," in content
    assert base64.b64encode(b"\x89PNGfakebytes").decode("ascii") in content


async def test_create_html_puts_placeholder_hint_for_images_into_prompt(
    ctx, storage, project, fake_llm,
):
    image = storage.new_file(
        project.id, path="", name="chart.png", content=b"x", origin="generated", mime="image/png",
    )
    fake_llm.default = '<img src="{{IMAGE1}}">'

    await registry.get("document.create_html").function(
        ctx, title="Page", content_instruction="Show an image.",
        images=[{"placeholder": "IMAGE1", "file_id": image.id}],
    )

    [history] = fake_llm.calls
    assert "{{IMAGE1}}" in history[-1]["content"]


async def test_create_html_raises_when_placeholder_missing_from_generated_html(
    ctx, storage, project, fake_llm,
):
    # Found live: the model passed images=[{"placeholder": "img1", ...}] but
    # wrote only <img src='img1'> in the HTML instead of <img src='{{img1}}'>.
    # Without a check .replace() then silently replaces nothing -- a quietly
    # broken page is reported as "done". A missing placeholder must fail
    # loudly instead -- now checked against the HTML the sub-call generated,
    # no longer against HTML passed in directly.
    image = storage.new_file(
        project.id, path="", name="chart.png", content=b"x", origin="generated", mime="image/png"
    )
    fake_llm.default = "<img src='IMAGE1'>"  # without the required double braces

    with pytest.raises(ValueError, match="IMAGE1"):
        await registry.get("document.create_html").function(
            ctx, title="Page", content_instruction="Show an image.",
            images=[{"placeholder": "IMAGE1", "file_id": image.id}],
        )


async def test_create_html_raises_when_image_placeholder_mentioned_but_no_images_argument(
    ctx, fake_llm,
):
    # Found live: the model wrote "[IMAGE1]"/"[IMAGE2]"/"[IMAGE3]" straight
    # into content_instruction (probably inspired by our own description,
    # which names "IMAGE1" as an example placeholder) WITHOUT passing the
    # images argument. The sub-call then dutifully produced a pretty
    # placeholder box with the text "[IMAGE1: ...]" -- the page reported
    # itself as "done" but contained no real image at all (no <img>, no data
    # URI). Without the images argument the placeholder check below (for
    # entry in images or []) never runs -- this case must fail loudly BEFORE,
    # not slip through quietly.
    fake_llm.default = "<html><body><div>[IMAGE1: photo of a cat]</div></body></html>"

    with pytest.raises(ValueError, match="IMAGE1"):
        await registry.get("document.create_html").function(
            ctx, title="Cats", content_instruction="Show the image [IMAGE1] and describe the cat.",
        )


async def test_create_html_allows_words_like_image_without_placeholder_pattern(ctx, storage, fake_llm):
    # Counter-check: a perfectly normal mention of "image" in running text
    # (without the specific IMAGE<number> pattern) must NOT be mistaken for a
    # forgotten images argument.
    fake_llm.default = "<html><body><p>A beautiful image of France.</p></body></html>"

    result = await registry.get("document.create_html").function(
        ctx, title="France", content_instruction="Describe why the image is so beautiful.",
    )

    text = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "A beautiful image of France." in text


def test_create_html_is_registered_and_writes():
    d = registry.get("document.create_html")
    assert d.role == "editor"
    assert d.writes is True
    assert d.resource == "gpu:chat"


async def test_create_html_with_update_file_id_raises_version(ctx, storage, fake_llm):
    fake_llm.default = "<html><body>Old</body></html>"
    first = await registry.get("document.create_html").function(
        ctx, title="Page", content_instruction="Old",
    )

    fake_llm.default = "<html><body>New</body></html>"
    second = await registry.get("document.create_html").function(
        ctx, title="Page", content_instruction="New",
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    assert storage.read_content(second.artifacts[0].id) == b"<html><body>New</body></html>"


async def test_create_html_strips_code_block_wrapper(ctx, storage, fake_llm):
    fake_llm.default = "```html\n<html><body>Text</body></html>\n```"

    result = await registry.get("document.create_html").function(
        ctx, title="Page", content_instruction="Text"
    )

    content = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "```" not in content
    assert content == "<html><body>Text</body></html>"


async def test_ocr_markdown_saves_md_artifact(ctx, storage, project, fake_media):
    # German document content stays data: the assistant must keep handling it.
    fake_media.ocr_answer = {"content": "# Rechnung\n\nBetrag: 42€", "parsed": None, "parse_error": None}
    page = storage.new_file(
        project.id, path="", name="page1.png", content=b"imagebytes", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="Invoice", file_ids=[page.id], mode="markdown"
    )

    assert len(result.artifacts) == 1
    file = result.artifacts[0]
    assert file.mime == "text/markdown"
    assert file.name.endswith(".md")
    assert storage.read_content(file.id) == "# Rechnung\n\nBetrag: 42€".encode("utf-8")


async def test_ocr_without_mode_raises(ctx, storage, project):
    # Found live: mode="markdown" used to be the silent default -- a model not
    # actively thinking about the fitting mode therefore automatically ended
    # up on the LESS reliable path for fact extraction (content lands only in
    # a file, no follow-up step guaranteed). mode is now REQUIRED, no silent
    # default any more -- a missing mode must fail loudly so the decision is
    # always made deliberately.
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    with pytest.raises(TypeError):
        await registry.get("document.ocr").function(ctx, title="X", file_ids=[page.id])


async def test_ocr_markdown_passes_all_pages_in_order(ctx, storage, project, fake_media):
    page1 = storage.new_file(
        project.id, path="", name="s1.png", content=b"one", origin="upload", mime="image/png"
    )
    page2 = storage.new_file(
        project.id, path="", name="s2.png", content=b"two", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(
        ctx, title="Several pages", file_ids=[page1.id, page2.id], mode="markdown"
    )

    [(name, arguments)] = fake_media.calls
    assert name == "document_ocr"
    assert arguments["images"] == [b"one", b"two"]


async def test_ocr_markdown_mode_is_passed_to_media_unchanged(ctx, storage, project, fake_media):
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(ctx, title="X", file_ids=[page.id], mode="markdown")

    [(_, arguments)] = fake_media.calls
    assert arguments["mode"] == "markdown"


async def test_ocr_with_update_file_id_raises_version(ctx, storage, project, fake_media):
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )
    fake_media.ocr_answer = {"content": "First draft", "parsed": None, "parse_error": None}
    first = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="markdown",
    )

    fake_media.ocr_answer = {"content": "Second draft", "parsed": None, "parse_error": None}
    second = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="markdown", update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    assert storage.read_content(second.artifacts[0].id) == b"Second draft"


async def test_ocr_structured_requires_template(ctx, storage, project):
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    with pytest.raises(ValueError):
        await registry.get("document.ocr").function(
            ctx, title="X", file_ids=[page.id], mode="structured"
        )


async def test_ocr_structured_returns_data_without_artifact(ctx, storage, project, fake_media):
    fake_media.ocr_answer = {"content": None, "parsed": {"amount": 42}, "parse_error": None}
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="Invoice", file_ids=[page.id], mode="structured",
        template='{"amount": "number"}',
    )

    assert result.artifacts == []
    assert result.data["result"] == {"amount": 42}


async def test_ocr_structured_passes_template_and_right_api_mode(ctx, storage, project, fake_media):
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"amount": "number"}',
    )

    [(_, arguments)] = fake_media.calls
    assert arguments["mode"] == "structured"
    assert arguments["template"] == '{"amount": "number"}'


async def test_ocr_detect_type_returns_data_without_artifact_and_right_api_mode(
    ctx, storage, project, fake_media
):
    fake_media.ocr_answer = {"content": None, "parsed": {"type": "invoice"}, "parse_error": None}
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="detect_type"
    )

    assert result.artifacts == []
    assert result.data["result"] == {"type": "invoice"}
    [(_, arguments)] = fake_media.calls
    assert arguments["mode"] == "document-detection"


async def test_ocr_passes_system_hint_to_media(ctx, storage, project, fake_media):
    # Found live (gateway fix): NuExtract3 only gets usable guidance
    # automatically in "structured" mode -- detect_type (document-detection)
    # needs its own system_hint for that, otherwise the model only
    # transcribes instead of classifying.
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="detect_type",
        system_hint="Classify the document type as JSON.",
    )

    [(_, arguments)] = fake_media.calls
    assert arguments["system_prompt"] == "Classify the document type as JSON."


async def test_ocr_system_hint_default_is_none(ctx, storage, project, fake_media):
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(ctx, title="X", file_ids=[page.id], mode="markdown")

    [(_, arguments)] = fake_media.calls
    assert arguments["system_prompt"] is None


async def test_ocr_structured_passes_default_instruction_against_approximations(
    ctx, storage, project, fake_media
):
    # Found live (with the gateway): when a value appears both as an exact
    # number in a table and as an approximation in the running text of the
    # same page (e.g. "just under half"), NuExtract3 reproducibly extracted
    # the number guessed from the running text (50) instead of the table value
    # (45) -- reproduced in isolation per page. Verified on the gateway side:
    # the /api/ocr field "instructions" (effective ONLY in mode="structured",
    # added to system_prompt, not a replacement for its built-in "structured"
    # default task) fixes this reliably. This instruction is therefore a
    # FIXED part of the tool itself, always passed -- not model prompt text
    # whose repetition one would have to rely on.
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"amount": "number"}',
    )

    [(_, arguments)] = fake_media.calls
    assert arguments["instructions"]
    instruction = arguments["instructions"].lower()
    assert "table" in instruction
    assert "running text" in instruction


async def test_ocr_structured_several_pages_merges_pages_into_one_list(
    ctx, storage, project, fake_media
):
    # Found live: NuExtract3 processes multi-page uploads page by page
    # INDEPENDENTLY -- with several images /api/ocr therefore returns a LIST
    # of per-page objects instead of a single merged result. Without merging,
    # every follow-up step had to guess which of e.g. 5 pages carries the
    # relevant values, AND copy them by hand from the history text (shortened
    # for readability) -- exactly that reproducibly led to a value read
    # correctly but corrupted while copying. List fields of the same name
    # across all pages are therefore concatenated (empty pages contribute
    # nothing), so a follow-up step can reach ONE single list structurally
    # through source_step_ordinal.
    fake_media.ocr_answer = {
        "content": None,
        "parsed": [
            {"industries": []},
            {"industries": [{"name": "Administration", "rate": None}]},
            {"industries": [{"name": "Administration", "rate": 35}, {"name": "IT & Software", "rate": 45}]},
            {"industries": []},
        ],
        "parse_error": None,
    }
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"industries": [...]}',
    )

    # The pure null duplicate for Administration (identical except for
    # rate=None) is dropped -- see test_..._removes_pure_null_duplicates
    # below for the dedicated test of this behaviour.
    assert result.data["result"] == {
        "industries": [
            {"name": "Administration", "rate": 35},
            {"name": "IT & Software", "rate": 45},
        ]
    }


async def test_ocr_structured_several_pages_removes_pure_null_duplicates(ctx, storage, project, fake_media):
    # Found live: merging (see above) only concatenates entries -- the same
    # category therefore often shows up several times, mostly because one
    # page (e.g. a title/methodology page) only knows the name without a value
    # (rate=None), while another page carries the real value. Such a pure
    # null duplicate (identical except for ONE field that is None in one
    # entry) carries no information and only confuses -- it is therefore
    # removed instead of leaving the choice to the follow-up step.
    fake_media.ocr_answer = {
        "content": None,
        "parsed": [
            {"industries": [{"name": "IT & Software", "rate": None}]},
            {"industries": [{"name": "IT & Software", "rate": 45}]},
            {"industries": []},
        ],
        "parse_error": None,
    }
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"industries": [...]}',
    )

    assert result.data["result"] == {"industries": [{"name": "IT & Software", "rate": 45}]}


async def test_ocr_structured_several_pages_keeps_contradicting_values(ctx, storage, project, fake_media):
    # Two REAL, different values for the same category (e.g. table vs. a
    # running-text approximation that slipped through despite the
    # instruction) must NOT be merged blindly / one of them dropped -- which
    # of the two is right can no longer be decided without page context.
    # Unlike the pure null duplicate, BOTH stay visible here.
    fake_media.ocr_answer = {
        "content": None,
        "parsed": [
            {"industries": [{"name": "IT & Software", "rate": 45}]},
            {"industries": [{"name": "IT & Software", "rate": 50}]},
        ],
        "parse_error": None,
    }
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"industries": [...]}',
    )

    assert result.data["result"] == {
        "industries": [{"name": "IT & Software", "rate": 45}, {"name": "IT & Software", "rate": 50}]
    }


async def test_ocr_structured_single_page_stays_unchanged(ctx, storage, project, fake_media):
    # A single image already yields a flat object (no list) -- merging must
    # not change anything here.
    fake_media.ocr_answer = {"content": None, "parsed": {"amount": 42}, "parse_error": None}
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template='{"amount": "number"}',
    )

    assert result.data["result"] == {"amount": 42}


async def test_ocr_markdown_and_detect_type_set_no_instructions(ctx, storage, project, fake_media):
    # According to the gateway, instructions only take effect in
    # mode="structured" -- in every other mode it should therefore stay None.
    page = storage.new_file(
        project.id, path="", name="s.png", content=b"x", origin="upload", mime="image/png"
    )

    await registry.get("document.ocr").function(ctx, title="X", file_ids=[page.id], mode="markdown")
    [(_, markdown_arguments)] = fake_media.calls
    assert markdown_arguments["instructions"] is None

    fake_media.calls.clear()
    await registry.get("document.ocr").function(ctx, title="X", file_ids=[page.id], mode="detect_type")
    [(_, type_arguments)] = fake_media.calls
    assert type_arguments["instructions"] is None


def test_ocr_is_registered_and_writes():
    d = registry.get("document.ocr")
    assert d.role == "editor"
    assert d.writes is True
    assert d.resource == "gpu:ocr"


async def test_ocr_several_pdfs_are_read_one_by_one(ctx, storage, project, fake_media):
    # Found in the evals (2026-12-11): two reports (2020, 2025) in ONE call were read as pages of one document, and
    # the page merge put both years' rates into one list -- the comparison then mixed them up (2 of 5 right). Each PDF
    # is a document of its own: read separately, results per file.
    answers = iter([
        {"content": None, "parsed": [{"industries": [{"name": "IT", "rate": 30}]}], "parse_error": None},
        {"content": None, "parsed": [{"industries": [{"name": "IT", "rate": 45}]}], "parse_error": None},
    ])
    seen = []

    async def ocr(images, **kw):
        seen.append(images)
        return next(answers)

    fake_media.document_ocr = ocr
    a = storage.new_file(project.id, path="", name="report_2020.pdf", content=b"A", origin="upload",
                         mime="application/pdf")
    b = storage.new_file(project.id, path="", name="report_2025.pdf", content=b"B", origin="upload",
                         mime="application/pdf")

    result = await registry.get("document.ocr").function(
        ctx, title="Rates", file_ids=[a.id, b.id], mode="structured", template='{"industries": [...]}',
    )

    assert seen == [[b"A"], [b"B"]]
    # by name only: the long file_id would eat the room the history has for the figures
    assert result.data["result"] == [
        {"name": "report_2020.pdf", "result": {"industries": [{"name": "IT", "rate": 30}]}},
        {"name": "report_2025.pdf", "result": {"industries": [{"name": "IT", "rate": 45}]}},
    ]


async def test_ocr_several_images_stay_pages_of_one_document(ctx, storage, project, fake_media):
    pages = [storage.new_file(project.id, path="", name=f"p{i}.png", content=bytes([i]), origin="upload",
                              mime="image/png") for i in range(2)]
    await registry.get("document.ocr").function(
        ctx, title="Scan", file_ids=[p.id for p in pages], mode="structured", template='{"x": "string"}',
    )
    assert [c for c in fake_media.calls if c[0] == "document_ocr"][0][1]["images"] == [b"\x00", b"\x01"]
    assert len([c for c in fake_media.calls if c[0] == "document_ocr"]) == 1


async def test_ocr_several_pdfs_as_markdown_give_one_file_with_a_part_each(ctx, storage, project, fake_media):
    answers = iter([{"content": "first text", "parsed": None, "parse_error": None},
                    {"content": "second text", "parsed": None, "parse_error": None}])

    async def ocr(images, **kw):
        return next(answers)

    fake_media.document_ocr = ocr
    a = storage.new_file(project.id, path="", name="a.pdf", content=b"A", origin="upload", mime="application/pdf")
    b = storage.new_file(project.id, path="", name="b.pdf", content=b"B", origin="upload", mime="application/pdf")

    result = await registry.get("document.ocr").function(
        ctx, title="Both", file_ids=[a.id, b.id], mode="markdown",
    )

    text = storage.read_content(result.artifacts[0].id).decode()
    assert text.index("## a.pdf") < text.index("first text") < text.index("## b.pdf") < text.index("second text")


async def test_ocr_structured_tidies_nested_lists_and_exact_duplicates(ctx, storage, project, fake_media):
    # Found in the evals (2026-12-11): a nested template ({"reports": [{"year", "rows": [...]}]}) kept a page's
    # name-only rows (rate null) and repeated rows; the real rates came after them and were cut off in the history.
    fake_media.ocr_answer = {"content": None, "parse_error": None, "parsed": [
        {"reports": [{"year": "2020", "rows": [{"name": "A", "rate": None}, {"name": "B", "rate": None}]}]},
        {"reports": [{"year": "2020", "rows": [{"name": "A", "rate": 35}, {"name": "B", "rate": 12},
                                               {"name": "B", "rate": 12}]}]},
    ]}
    page = storage.new_file(project.id, path="", name="s.pdf", content=b"x", origin="upload", mime="application/pdf")
    result = await registry.get("document.ocr").function(
        ctx, title="X", file_ids=[page.id], mode="structured", template="{}",
    )
    assert result.data["result"] == {"reports": [{"year": "2020", "rows": [{"name": "A", "rate": 35},
                                                                           {"name": "B", "rate": 12}]}]}
