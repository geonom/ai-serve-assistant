"""document.write: creates a new Markdown document from content the plan
supplies, or updates a file the assistant ITSELF produced earlier (versioned
through file_versions) -- never an uploaded original; Storage.update()
already enforces that. An update is applied at once (no confirmation gate)
-- the previous version is kept and can be restored with one click through
the roll-back button on the job card.

document.create_pdf: multi-page PDF from text + image per page (e.g. an
illustrated story). Dependency-free through matplotlib's PdfPages, which the
project already uses for charts -- no WeasyPrint/reportlab needed.

document.create_html: self-contained HTML page. Images are embedded as
base64 data: URIs instead of linking /files/{id}/content -- just like the
PDF, the file should be portable and work outside the running assistant
server.

document.ocr: document understanding through NuExtract3 (the gateway's
/api/ocr, synchronous -- no queue as with ComfyUI). Three modes: Markdown
transcription (writes a document, like document.write), structured
extraction against a self-written template, and plain document type
detection -- the last two return an answer through Result.data instead of a
file (same pattern as image.analyze)."""
import base64
import io
import json
import re

import matplotlib

matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from assistant.tools.registry import (  # noqa: E402
    Context, Result, ordinal_not_found_message, result_by_ordinal, tool,
)


def _strip_code_block(text: str) -> str:
    # Language models sometimes wrap free-text answers in ```html/```markdown
    # code blocks despite being told not to -- strip them defensively before
    # the text is stored as file content.
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _data_grounding(ctx: Context, source_step_ordinals: list[int] | None) -> str:
    # Found live: a vague content_instruction ("refer to the data") gives the
    # sub-call nothing concrete to reproduce -- it then invents plausible but
    # wrong numbers. Appending the exact data of earlier, already finished
    # steps of the SAME job to the prompt reduces (though cannot fully rule
    # out) the risk of invention. Uses the same ctx.previous_results
    # machinery as table.create_csv's source_step_ordinal.
    if not source_step_ordinals:
        return ""
    blocks = []
    for ordinal in source_step_ordinals:
        result = result_by_ordinal(ctx.previous_results, ordinal)
        if result is None:
            raise ValueError(ordinal_not_found_message(ordinal))
        blocks.append(
            f"Step {ordinal} ({result['tool']}):\n"
            f"{json.dumps(result['data'], ensure_ascii=False, indent=2)}"
        )
    return (
        "\n\nThe following data is already fixed exactly -- take it over unchanged when you "
        "mention it, do NOT invent numbers of your own:\n" + "\n\n".join(blocks)
    )


@tool(
    name="document.write",
    description=(
        "Creates a new Markdown document. content_instruction describes what the document "
        "should be about (briefly, e.g. \"Short overview of project X\") -- the actual document "
        "text is derived from it, not written by you. To update a document that was ITSELF "
        "created earlier with this tool (never an uploaded one!), also pass update_file_id -- "
        "the change is applied at once, the previous version is kept and can be restored with "
        "one click. If the text refers to previously computed numbers (e.g. from table.compare "
        "or table.compute), pass their step ordinal(s) in source_step_ordinals instead of only "
        "paraphrasing the numbers in content_instruction. "
        "IMPORTANT: source_step_ordinals works ONLY for steps of THIS job (numbering starts at "
        "0 again with every new job) -- if the text refers to numbers from an EARLIER job in the "
        "same chat (e.g. a previous message already compared/computed them), there is no ordinal "
        "reference for them. In that case state these numbers directly in content_instruction "
        "(they are already in the chat history so far) and leave out source_step_ordinals."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "content_instruction": {"type": "string"},
            "source_step_ordinals": {"type": "array", "items": {"type": "integer"}},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "content_instruction"],
    },
    role="editor",
    writes=True,
    resource="gpu:chat",
    duration_s=15,
    label="Create document",
    history="Creating document …",
)
async def write(
    ctx: Context, title: str, content_instruction: str, source_step_ordinals: list[int] | None = None,
    update_file_id: str | None = None,
) -> Result:
    instruction = (
        f"Write a complete Markdown document titled \"{title}\". "
        f"Content: {content_instruction}{_data_grounding(ctx, source_step_ordinals)}\n\n"
        "Answer ONLY with the Markdown text, no "
        "surrounding code block, no commentary before or after."
    )
    parts = [delta async for delta in ctx.llm.reply([{"role": "user", "content": instruction}])]
    content = _strip_code_block("".join(parts))

    if update_file_id:
        file = ctx.storage.update(update_file_id, content=content.encode("utf-8"), mime="text/markdown")
        summary = f'Document "{title}" updated'
    else:
        file = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".md"),
            content=content.encode("utf-8"),
            origin="generated",
            mime="text/markdown",
        )
        summary = f'Document "{title}" created'
    return Result(artifacts=[file], summary=summary)


def _draw_page(ctx: Context, text: str, image_file_id: str | None):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    if image_file_id:
        image = plt.imread(io.BytesIO(ctx.storage.read_content(image_file_id)), format="png")
        ax_image = fig.add_axes((0.05, 0.4, 0.9, 0.55))
        ax_image.imshow(image)
        ax_image.axis("off")
        ax_text = fig.add_axes((0.05, 0.05, 0.9, 0.3))
    else:
        ax_text = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax_text.axis("off")
    ax_text.text(0, 1, text, fontsize=12, wrap=True, va="top", ha="left")
    return fig


@tool(
    name="document.create_pdf",
    description=(
        "Creates a multi-page PDF from a list of pages, optionally with one image per page "
        "(e.g. an illustrated story). content_instruction per page describes what THIS page "
        "should be about (briefly) -- the actual page text is derived from it, not written by "
        "you. If a page should refer to a previously created image or chart (e.g. 'see chart "
        "below'), that page MUST have image_file_id set -- merely mentioning it in the page text "
        "embeds nothing. Check the history for the file_id (e.g. from an earlier chart.* or "
        "image.generate result). If the report refers to previously computed numbers (e.g. from "
        "table.compare or table.compute), pass their step ordinal(s) -- either in "
        "source_step_ordinals for the WHOLE report, or per page in "
        "pages[].source_step_ordinals if only individual pages refer to the numbers. "
        "To update a PDF that was ITSELF created earlier with this tool (never an uploaded "
        "one!), also pass update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "pages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content_instruction": {"type": "string"},
                        "image_file_id": {"type": "string"},
                        "source_step_ordinals": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["content_instruction"],
                },
            },
            "source_step_ordinals": {"type": "array", "items": {"type": "integer"}},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "pages"],
    },
    role="editor",
    writes=True,
    resource="gpu:chat",
    duration_s=20,
    label="Create PDF",
    history="Creating PDF …",
)
async def create_pdf(
    ctx: Context, title: str, pages: list[dict], source_step_ordinals: list[int] | None = None,
    update_file_id: str | None = None,
) -> Result:
    # Found live: the model set source_step_ordinals PER PAGE on its own
    # initiative (like image_file_id, which always was per page) -- a per-page
    # value is therefore preferred, the document-wide argument stays as the
    # fallback for pages without one.
    document_grounding = _data_grounding(ctx, source_step_ordinals)
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for page in pages:
            page_ordinals = page.get("source_step_ordinals")
            grounding = (
                _data_grounding(ctx, page_ordinals) if page_ordinals else document_grounding
            )
            instruction = (
                f"Write the text for a single page of a document titled "
                f"\"{title}\". Content of this page: {page.get('content_instruction', '')}{grounding}\n\n"
                "Answer ONLY with the page text (short running text), no need to repeat the title."
            )
            parts = [delta async for delta in ctx.llm.reply([{"role": "user", "content": instruction}])]
            text = _strip_code_block("".join(parts))
            fig = _draw_page(ctx, text, page.get("image_file_id"))
            pdf.savefig(fig)
            plt.close(fig)

    content = buffer.getvalue()
    if update_file_id:
        file = ctx.storage.update(update_file_id, content=content, mime="application/pdf")
        summary = f'PDF "{title}" with {len(pages)} page(s) updated'
    else:
        file = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".pdf"),
            content=content,
            origin="generated",
            mime="application/pdf",
        )
        summary = f'PDF "{title}" with {len(pages)} page(s) created'
    return Result(artifacts=[file], summary=summary)


@tool(
    name="document.create_html",
    description=(
        "Creates a self-contained HTML page, optionally with embedded images. "
        "content_instruction describes what the page should be about (briefly) -- the actual "
        "HTML is derived from it, not written by you. IMPORTANT: every image in images needs "
        "its OWN marker, exactly in double curly braces, "
        "e.g. images=[{\"placeholder\": \"IMAGE1\", \"file_id\": \"...\"}] -- name this "
        "placeholder in content_instruction so it ends up in the right place in the generated "
        "HTML. CAUTION: merely mentioning something like \"[IMAGE1]\" in content_instruction "
        "WITHOUT the images argument embeds NO image -- check the history for the file_id of the "
        "wanted image (e.g. from an earlier image.generate result) and pass it in images. If the "
        "text refers to previously computed numbers (e.g. from table.compare or table.compute), "
        "pass their step ordinal(s) in source_step_ordinals instead of only paraphrasing the "
        "numbers in content_instruction. "
        "To update a page that was ITSELF created earlier with this tool "
        "(never an uploaded one!), also pass update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "content_instruction": {"type": "string"},
            "images": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "placeholder": {"type": "string"},
                        "file_id": {"type": "string"},
                    },
                    "required": ["placeholder", "file_id"],
                },
            },
            "source_step_ordinals": {"type": "array", "items": {"type": "integer"}},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "content_instruction"],
    },
    role="editor",
    writes=True,
    resource="gpu:chat",
    duration_s=15,
    label="Create HTML page",
    history="Creating HTML page …",
)
async def create_html(
    ctx: Context, title: str, content_instruction: str, images: list[dict] | None = None,
    source_step_ordinals: list[int] | None = None, update_file_id: str | None = None,
) -> Result:
    if not images:
        # Found live: the model wrote "[IMAGE1]"/"[IMAGE2]" straight into
        # content_instruction -- probably inspired by our own description,
        # which names "IMAGE1" as an example placeholder -- WITHOUT passing
        # the images argument. The sub-call then dutifully produced a
        # placeholder box with exactly that text, the page reported itself as
        # "done" but contained not a single real image. Without images the
        # placeholder check further down (for entry in images or []) never
        # runs -- this case must fail loudly BEFORE, not slip through quietly
        # as a success.
        mentioned_placeholder = re.search(r"IMAGE\d+", content_instruction)
        if mentioned_placeholder:
            raise ValueError(
                f"content_instruction mentions an image placeholder like "
                f"{mentioned_placeholder.group()!r}, but the images argument was not "
                "given -- without images=[{'placeholder': ..., 'file_id': ...}] NO real "
                "image is embedded. Check the history for the file_id of the wanted "
                "image (e.g. from an earlier image.generate result) and pass it in images."
            )
    placeholder_hint = ""
    if images:
        entries = "\n".join(f"- {{{{{i['placeholder']}}}}}" for i in images)
        placeholder_hint = (
            "\n\nInsert the following image placeholders at a fitting place, written EXACTLY "
            f"like this (double curly braces), e.g. <img src='{{{{PLACEHOLDER}}}}'>:\n{entries}"
        )
    instruction = (
        f"Write a complete, self-contained HTML page (with <html>/<head>/<body>, "
        f"preferably with some embedded CSS for an appealing layout) titled "
        f"\"{title}\". Content: {content_instruction}{placeholder_hint}"
        f"{_data_grounding(ctx, source_step_ordinals)}\n\n"
        "Answer ONLY with the HTML source, no surrounding code block, no "
        "commentary before or after."
    )
    parts = [delta async for delta in ctx.llm.reply([{"role": "user", "content": instruction}])]
    html = _strip_code_block("".join(parts))

    for entry in images or []:
        placeholder_text = "{{" + entry["placeholder"] + "}}"
        if placeholder_text not in html:
            # Found live: without this check .replace() silently replaces
            # nothing for a misspelt placeholder -- a quietly broken page would
            # be reported as "done" instead of failing loudly. Checks against
            # the HTML the sub-call generated, no longer against HTML passed
            # in directly by the model.
            raise ValueError(
                f"Placeholder {placeholder_text!r} does not occur in the generated HTML -- the "
                "image instruction was evidently not clear enough."
            )
        image_file = ctx.storage.get_file(entry["file_id"])
        raw = ctx.storage.read_content(entry["file_id"])
        mime = image_file.mime or "application/octet-stream"
        data_uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        html = html.replace(placeholder_text, data_uri)

    content = html.encode("utf-8")
    if update_file_id:
        file = ctx.storage.update(update_file_id, content=content, mime="text/html")
        summary = f'HTML page "{title}" updated'
    else:
        file = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".html"),
            content=content,
            origin="generated",
            mime="text/html",
        )
        summary = f'HTML page "{title}" created'
    return Result(artifacts=[file], summary=summary)


# LLM-friendly mode values -> the actual "mode" values the gateway's /api/ocr
# (NuExtract3) expects. "content" and "template-generation" are deliberately
# not offered -- not asked for, may be added later.
_OCR_API_MODE = {
    "markdown": "markdown",
    "structured": "structured",
    "detect_type": "document-detection",
}

# Found live (with the gateway): when a value on a page appears both exactly in
# a table and as an approximation in the surrounding running text (e.g. "in IT
# & software ... just under half" next to a table cell with 45), NuExtract3
# reproducibly extracted the number guessed from the running text (50) instead
# of the table value -- reproduced in isolation on exactly that page. Verified
# on the gateway side: the /api/ocr field "instructions" (effective ONLY in
# mode="structured", added to system_prompt instead of replacing its built-in
# "structured" default task) fixes this reliably. IMPORTANT (corrected after
# review): a blanket "only from tables, otherwise empty" instruction would be
# a new error of its own -- many documents state a value ONLY in running text
# (no table present), and then that is the only, legitimate source. The
# instruction is therefore a PRECEDENCE rule, not a block: on a conflict the
# table wins (above all against recognisably approximate wording like "just
# under half"), but an exact number that appears only in running text is
# still extracted normally. Checked live against the real gateway with both
# cases on the same page (table value beats approximation; an exact value
# found only in running text is kept) -- not only against the originally
# reproduced failure. Hard-wired instead of expected from the calling model
# via system_hint, because the live evals showed that can't be relied on (the
# model knew nothing about this failure pattern inside the OCR model).
_OCR_STRUCTURED_INSTRUCTION = (
    "If a field has both a table cell and a statement in the running text, the "
    "TABLE VALUE takes precedence -- especially when the running-text statement "
    "is approximate, rounded or paraphrased in words (e.g. 'just under half', "
    "'roughly a third', 'about twice as many'): those are NOT exact values, even "
    "if they look plausible. If, on the other hand, there is NO table for a "
    "field on this page but only an EXACT statement in the running text (a "
    "concrete number, not a verbal approximation), extract it quite normally -- "
    "running text is a legitimate source when it is the only one."
)


@tool(
    name="document.ocr",
    description=(
        "Reads the content of one or more image files (pages of ONE document, e.g. scanned "
        "pages, in the right order) through document understanding. Several PDFs are several "
        "documents: each is read on its own, and the result lists them one by one (name, result) -- "
        "so keep the template flat (one list of rows), no level for the year or document. "
        "Takes image files and PDFs (ai-serve renders a PDF page by page, at most 50 pages). "
        "mode is REQUIRED -- choose it by WHAT you need the "
        "result for, not by a default value:\n"
        "- Do you need particular facts/numbers/fields from the document in order to use them "
        "in a FURTHER step (e.g. for table.compute, a comparison, a report)? -> "
        "mode=\"structured\" with a fitting template (as text, e.g. "
        "'{\"industries\": [{\"name\": \"string\", \"rate\": \"number\"}]}'). The values arrive "
        "IMMEDIATELY through data in this history -- no follow-up step needed, no risk of "
        "inventing values. template is REQUIRED in this mode.\n"
        "- Should the COMPLETE, readable transcription itself be the result, without the "
        "content being needed right away in a next step (e.g. 'digitise this scanned "
        "document', 'read the uploaded scans in as text for me')? -> "
        "mode=\"markdown\", transcribes text/tables/structure and saves the result as a new "
        "document. CAUTION: the content then ends up ONLY in this new file, NOT visible in this "
        "history (only a success message plus the file_id). If you DO still need numbers/facts "
        "from it in a follow-up step, you MUST first fetch them with a reading step of their "
        "own (e.g. text.summarize with exactly this file_id and a targeted question) BEFORE you "
        "use them -- never call a computing/comparison step with estimated or placeholder values "
        "(e.g. 0 as a \"gap filler\"), assuming you will correct them later.\n"
        "- mode=\"detect_type\" only determines what kind of document it is, "
        "likewise through data -- WITHOUT system_hint the model here only transcribes the "
        "content instead of classifying it (there is no built-in default task for this mode), "
        "so in this mode ALWAYS pass a system_hint, e.g. 'Classify the "
        "document type as JSON {\"document_type\": ..., \"confidence\": ...}.'.\n"
        "system_hint is an additional instruction to the OCR model itself (not to "
        "you) -- with mode=\"markdown\" only needed if the built-in default task "
        "(clean Markdown transcription) doesn't fit. To update a document that was ITSELF "
        "created earlier with mode=\"markdown\" (never an uploaded one!), "
        "also pass update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "file_ids": {"type": "array", "items": {"type": "string"}},
            "mode": {"type": "string", "enum": ["markdown", "structured", "detect_type"]},
            "template": {"type": "string"},
            "system_hint": {"type": "string"},
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "file_ids", "mode"],
    },
    role="editor",
    writes=True,
    resource="gpu:ocr",
    duration_s=20,
    label="Read document with OCR",
    history="Reading document …",
)
async def ocr(
    ctx: Context,
    title: str,
    file_ids: list[str],
    mode: str,
    template: str | None = None,
    system_hint: str | None = None,
    update_file_id: str | None = None,
) -> Result:
    if mode == "structured" and not template:
        raise ValueError("mode='structured' needs a template (a description of the fields to extract)")
    async def read(fids: list[str]) -> dict:
        return await ctx.media.document_ocr(
            [ctx.storage.read_content(fid) for fid in fids],
            mode=_OCR_API_MODE[mode],
            template=template,
            system_prompt=system_hint,
            instructions=_OCR_STRUCTURED_INSTRUCTION if mode == "structured" else None,
        )

    # Several files with a PDF among them are several documents: each is read on its own (found in the evals,
    # 2026-12-11: two reports in one call were merged page by page into one list, mixing up the two years). Several
    # images stay the pages of one document.
    files = [ctx.storage.get_file(fid) for fid in file_ids]
    if len(files) > 1 and any(f.mime == "application/pdf" for f in files):
        parts = [(f, await read([f.id])) for f in files]
        if mode == "markdown":
            content = "\n\n".join(f"## {f.name}\n\n{answer['content'] or ''}" for f, answer in parts)
            answer = {"content": content}
        else:
            results = [{"name": f.name, "result": _ocr_data(mode, answer)} for f, answer in parts]
            return Result(data={"result": results},
                          summary=f'"{title}" evaluated ({mode}), {len(results)} documents one by one')
    else:
        answer = await read(file_ids)

    if mode == "markdown":
        content = (answer["content"] or "").encode("utf-8")
        if update_file_id:
            file = ctx.storage.update(update_file_id, content=content, mime="text/markdown")
            summary = f'Document "{title}" updated with OCR'
        else:
            file = ctx.storage.new_file(
                ctx.project_id,
                path="",
                name=ctx.unique_name(title, ".md"),
                content=content,
                origin="generated",
                mime="text/markdown",
            )
            summary = f'Document "{title}" read with OCR'
        return Result(artifacts=[file], summary=summary)

    # structured/detect_type: the result is an answer, not a file -- same
    # pattern as image.analyze (purely informational, no artifact).
    return Result(data={"result": _ocr_data(mode, answer)}, summary=f'"{title}" evaluated ({mode})')


def _ocr_data(mode: str, answer: dict):
    data = answer["parsed"] if answer["parsed"] is not None else answer["content"]
    if mode == "structured" and isinstance(data, list):
        data = _merge_pages(data)
    return data


def _merge_pages(pages: list) -> dict:
    # Found live: NuExtract3 processes multi-page uploads page by page
    # INDEPENDENTLY (no knowledge across pages) -- with several images/PDF
    # pages /api/ocr therefore returns, for mode="structured", a LIST of
    # per-page objects instead of a single merged result (most of them
    # empty/null, e.g. a title page or plain running text without the fields
    # sought). Without merging, a follow-up step had to find out on its own
    # which of e.g. 5 pages carries the relevant values, AND copy them by hand
    # from the (shortened for readability) history text instead of taking
    # them over structurally through source_step_ordinal -- exactly that
    # reproducibly led to a value read correctly but corrupted while copying
    # (68 -> 55, found nowhere in the real data).
    # List fields of the same name (the most common form, e.g. a template
    # with a list of rows) are concatenated across all pages. Single-value
    # fields of the same name keep the first non-null value (some page has
    # usually recognised it).
    merged: dict = {}
    for page in pages:
        if not isinstance(page, dict):
            continue
        for key, value in page.items():
            if isinstance(value, list):
                so_far = merged.setdefault(key, [])
                if isinstance(so_far, list):
                    so_far.extend(value)
            elif merged.get(key) is None:
                merged[key] = value
    for key, value in merged.items():
        if isinstance(value, list):
            merged[key] = _without_redundant_null_duplicates(value)
    return merged


def _without_redundant_null_duplicates(entries: list) -> list:
    # Found live: the concatenation above often makes the same category show
    # up several times -- mostly because one page (e.g. a title/methodology
    # page) only knows the name without a value (rate=None), while another
    # page carries the real value. Such a duplicate, which differs from
    # another entry ONLY in a null field, carries no information -- it is
    # removed so a follow-up step doesn't have to choose between two entries
    # for the same category while copying (reproduced live: exactly that
    # choice went wrong while copying). REAL, contradicting values (e.g. table
    # vs. a running-text approximation that slipped through despite the
    # instruction) are deliberately NOT touched -- which one is right can no
    # longer be decided without page context, silently dropping one would be
    # guesswork.
    # Since 2026-12-11 (found in the evals) the same holds inside nested lists (a template like {"reports":
    # [{"year", "rows": [...]}]}), and an exact repeat is dropped too: an entry goes when another one says
    # everything it says (equal, or it has null/empty where the other has a value) -- the leftovers had pushed the
    # real figures past what the history shows.
    entries = [_tidy(e) for e in entries]
    redundant_indices = set()
    for i, candidate in enumerate(entries):
        for j, other in enumerate(entries):
            if i == j or j in redundant_indices or not _covered(candidate, other):
                continue
            if candidate == other and i < j:
                continue                      # of two equal entries the first stays
            redundant_indices.add(i)
            break
    return [e for i, e in enumerate(entries) if i not in redundant_indices]


def _tidy(value):
    if isinstance(value, dict):
        return {k: _tidy(v) for k, v in value.items()}
    if isinstance(value, list):
        return _without_redundant_null_duplicates(value)
    return value


def _covered(value, by) -> bool:
    """Does `by` say everything `value` says? (equal, or value is null/empty there)"""
    if value is None or value == [] or value == {} or value == by:
        return True
    if isinstance(value, dict) and isinstance(by, dict):
        return set(value) == set(by) and all(_covered(value[k], by[k]) for k in value)
    if isinstance(value, list) and isinstance(by, list):
        return all(any(_covered(v, b) for b in by) for v in value)
    return False
