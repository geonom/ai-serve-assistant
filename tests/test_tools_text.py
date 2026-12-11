from assistant.tools import registry


async def test_summarize_returns_llm_answer_in_result_and_data(ctx, fake_llm):
    fake_llm.default = "Short version of the text."

    result = await registry.get("text.summarize").function(ctx, text="A long text.")

    assert result.summary == "Short version of the text."
    assert result.data == {"summary": "Short version of the text."}
    assert result.artifacts == []


async def test_summarize_puts_question_into_instruction(ctx, fake_llm):
    await registry.get("text.summarize").function(
        ctx, text="A text about climate policy.", question="Which measures are named?"
    )

    [history] = fake_llm.calls
    content = history[-1]["content"]
    assert "Which measures are named?" in content
    assert "A text about climate policy." in content


async def test_summarize_reads_text_from_file_when_file_id_given(ctx, storage, project, fake_llm):
    # A follow-up step only sees a file_id in the history, never the full file
    # content (that would be too big to pass through a JSON argument) -- so
    # text.summarize must also be able to read directly from a file, not only
    # take literal text.
    stored = storage.new_file(
        project.id, path="", name="transcript.txt", content="The content of the file.".encode("utf-8"),
        origin="generated", mime="text/plain",
    )

    await registry.get("text.summarize").function(ctx, file_id=stored.id)

    [history] = fake_llm.calls
    assert "The content of the file." in history[-1]["content"]


async def test_summarize_without_text_and_file_id_raises(ctx):
    import pytest

    with pytest.raises(ValueError):
        await registry.get("text.summarize").function(ctx)


async def test_summarize_prefers_literal_text_over_file_id(ctx, storage, project, fake_llm):
    # Found live: the LLM sometimes gave BOTH -- a good text it had already
    # written itself AND (redundantly/by mistake) the file_id of a NON-text
    # file (e.g. the original PDF). file_id used to overwrite text
    # unconditionally and raised a raw UnicodeDecodeError when decoding the
    # PDF's binary data as UTF-8. An explicitly given text must take
    # precedence.
    pdf_file = storage.new_file(
        project.id, path="", name="original.pdf", content=b"\x25\x50\x44\x46\xe2\x00\xff",
        origin="upload", mime="application/pdf",
    )

    await registry.get("text.summarize").function(
        ctx, text="Summary already written.", file_id=pdf_file.id,
    )

    [history] = fake_llm.calls
    assert "Summary already written." in history[-1]["content"]


async def test_summarize_with_file_id_of_non_text_file_raises_clear_message(
    ctx, storage, project
):
    import pytest

    pdf_file = storage.new_file(
        project.id, path="", name="original.pdf", content=b"\x25\x50\x44\x46\xe2\x00\xff",
        origin="upload", mime="application/pdf",
    )

    with pytest.raises(ValueError, match="application/pdf"):
        await registry.get("text.summarize").function(ctx, file_id=pdf_file.id)


async def test_summarize_with_file_id_of_epub_raises_and_points_to_knowledge_search(
    ctx, storage, project
):
    # Found live: the error message explicitly pointed to knowledge.search
    # for the PDF, but not for the (later added) EPUB -- so the model blindly
    # repeated the failing call instead of switching to the known workaround.
    import pytest

    epub_file = storage.new_file(
        project.id, path="", name="book.epub", content=b"PK\x03\x04...",
        origin="upload", mime="application/epub+zip",
    )

    with pytest.raises(ValueError, match="EPUB") as exc_info:
        await registry.get("text.summarize").function(ctx, file_id=epub_file.id)
    assert "knowledge.search" in str(exc_info.value)


async def test_summarize_reads_docx_directly_without_knowledge_search(ctx, storage, project, fake_llm):
    # Found live: PDF stays deliberately excluded (can get very long,
    # knowledge.search exists for it), but DOCX/ODT/PPTX are typically short
    # documents -- their full text can be extracted directly instead of
    # forcing the detour through indexing + search (which, for a simple
    # "summarize the whole file" request without a concrete search question,
    # ran live into an endless loop of ever new search requests).
    import io

    import docx

    doc = docx.Document()
    doc.add_paragraph("The content of the Word document.")
    buffer = io.BytesIO()
    doc.save(buffer)
    stored = storage.new_file(
        project.id, path="", name="a.docx", content=buffer.getvalue(), origin="upload",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    await registry.get("text.summarize").function(ctx, file_id=stored.id)

    [history] = fake_llm.calls
    assert "The content of the Word document." in history[-1]["content"]


async def test_summarize_without_question_still_includes_text(ctx, fake_llm):
    await registry.get("text.summarize").function(ctx, text="Just a text without a question.")

    [history] = fake_llm.calls
    assert "Just a text without a question." in history[-1]["content"]


def test_summarize_is_registered_as_reading():
    d = registry.get("text.summarize")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "gpu:chat"


async def test_summarize_chat_returns_llm_answer(ctx, fake_llm):
    import dataclasses

    fake_llm.default = "Summary of the chat so far."
    ctx_with_context = dataclasses.replace(
        ctx, goal="Write a report about France", thread_context="Previous job: pictures generated.",
    )

    result = await registry.get("text.summarize_chat").function(ctx_with_context)

    assert result.summary == "Summary of the chat so far."
    assert result.data == {"summary": "Summary of the chat so far."}


async def test_summarize_chat_puts_goal_and_thread_context_into_prompt(ctx, fake_llm):
    import dataclasses

    ctx_with_context = dataclasses.replace(
        ctx, goal="Write a report about France", thread_context="Previous job: pictures generated.",
    )

    await registry.get("text.summarize_chat").function(ctx_with_context)

    [history] = fake_llm.calls
    content = history[-1]["content"]
    assert "Write a report about France" in content
    assert "Previous job: pictures generated." in content


async def test_summarize_chat_includes_question(ctx, fake_llm):
    import dataclasses

    ctx_with_context = dataclasses.replace(
        ctx, goal="Write a report about France", thread_context="Previous job: pictures generated.",
    )

    await registry.get("text.summarize_chat").function(
        ctx_with_context, question="Which pictures were generated already?"
    )

    [history] = fake_llm.calls
    assert "Which pictures were generated already?" in history[-1]["content"]


async def test_summarize_chat_without_thread_context_makes_no_llm_call(ctx, fake_llm):
    import dataclasses

    ctx_without_context = dataclasses.replace(ctx, goal="Write a report about France", thread_context=None)

    result = await registry.get("text.summarize_chat").function(ctx_without_context)

    assert fake_llm.calls == []
    assert "No" in result.summary


def test_summarize_chat_is_registered_as_reading():
    d = registry.get("text.summarize_chat")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "gpu:chat"
