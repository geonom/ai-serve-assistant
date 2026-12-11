"""text.summarize: summarizes a text, optionally focused on a question. Uses ctx.llm (chat LLM), not ctx.media
(that is only for media/vision) -- the first tool that produces free text instead of only processing media or
structuring data.

DOCX/ODT/PPTX (found live) are read directly by file_id (full text via extraction.extract), PDF and EPUB
deliberately NOT: both can get very long, knowledge.search exists for them; DOCX/ODT/PPTX are typically short
enough for a direct full-text summary. Without this direct way a simple "summarize the whole file" request ran live
into an endless loop of knowledge.search requests without a concrete search question. Found live: the refusal
message at first didn't name EPUB (only PDF), although EPUB is excluded just the same -- without the hint to
knowledge.search a model blindly repeated the failing call instead of switching."""
from assistant.knowledge import extraction
from assistant.tools.registry import Context, Result, tool

_TEXT_MIMES = {"text/plain", "text/markdown"}
_DIRECTLY_EXTRACTABLE_MIMES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
    "application/vnd.oasis.opendocument.text",  # .odt
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # .pptx
}


@tool(
    name="text.summarize",
    description=(
        "Summarizes a text, optionally focused on a particular question. Give EXACTLY ONE of "
        "the two: text (the text itself, e.g. content already visible in the history) or "
        "file_id (an existing file -- text/plain, text/markdown, DOCX, ODT or PPTX; NEVER "
        "a PDF or EPUB). file_id is the right way to process further the content of an earlier step "
        "(e.g. a transcript) or an uploaded document without passing the full "
        "text through an argument -- for a PDF or EPUB (they can get very long) "
        "or for a targeted question/search for figures in one of the named file types, instead "
        "use knowledge.search first and pass its found text here as text."
    ),
    schema={
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "file_id": {"type": "string"},
            "question": {"type": "string"},
        },
        "required": [],
    },
    role="reader",
    writes=False,
    resource="gpu:chat",
    duration_s=15,
    label="Summarize text",
    history="Summarizing text …",
)
async def summarize(
    ctx: Context, question: str = "", text: str | None = None, file_id: str | None = None
) -> Result:
    # text takes precedence over file_id -- an LLM live sometimes gave both
    # (a text it had already written itself AND, redundantly/by mistake, the
    # file_id of a non-text file such as the original PDF); file_id must not
    # overwrite an explicitly given text.
    if text is None and file_id is not None:
        source = ctx.storage.get_file(file_id)
        if source.mime in _DIRECTLY_EXTRACTABLE_MIMES:
            segments = extraction.extract(ctx.storage.read_content(file_id), mime=source.mime)
            text = "\n\n".join(s.text for s in segments)
        elif source.mime not in _TEXT_MIMES:
            raise ValueError(
                f"file_id={file_id!r} is not a text file (mime={source.mime!r}) -- "
                "text.summarize can only read text/plain, text/markdown, DOCX, ODT or PPTX "
                "(for PDF or EPUB use knowledge.search first instead)."
            )
        else:
            text = ctx.storage.read_content(file_id).decode("utf-8")
    if text is None:
        raise ValueError("Either text or file_id must be given")

    if question:
        instruction = f"Summarize the following text, focusing on: {question}\n\n{text}"
    else:
        instruction = f"Summarize the following text:\n\n{text}"

    parts = [delta async for delta in ctx.llm.reply([{"role": "user", "content": instruction}])]
    summary = "".join(parts).strip()
    # The FULL summary belongs in Result.summary, not just a short label --
    # that is the field job_runner.py puts into the history for the next
    # thinking step (without the actual data in the history a follow-up step
    # can't make use of it).
    return Result(data={"summary": summary}, summary=summary)


@tool(
    name="text.summarize_chat",
    description=(
        "Summarizes earlier messages/jobs in this chat, focused on the current goal "
        "(optionally also focused on a particular question). Use this tool when for "
        "the current step you lack the connection to what was discussed earlier in this chat, or it is "
        "unclear. You do already know the history, but a focused summary can be more "
        "helpful here than thinking it through anew yourself."
    ),
    schema={
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": [],
    },
    role="reader",
    writes=False,
    resource="gpu:chat",
    duration_s=15,
    label="Summarize chat",
    history="Summarizing the chat so far …",
)
async def summarize_chat(ctx: Context, question: str = "") -> Result:
    if not ctx.thread_context:
        text = "No earlier messages or jobs found in this chat."
        return Result(data={"summary": text}, summary=text)

    instruction = (
        f"The actual goal right now is: \"{ctx.goal}\"\n\n"
        f"Context so far from this chat (earlier messages/jobs):\n{ctx.thread_context}\n\n"
        + (f"Focus the summary especially on: {question}\n\n" if question else "")
        + "Summarize what is relevant for the current goal -- short and concrete, "
          "no unimportant details."
    )
    parts = [delta async for delta in ctx.llm.reply([{"role": "user", "content": instruction}])]
    summary = "".join(parts).strip()
    return Result(data={"summary": summary}, summary=summary)
