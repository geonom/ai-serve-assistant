"""knowledge.search: the first purely reading tool -- runs without a start confirmation ("reading only ->
immediately"). Searches only the current project; several project_ids at once are not offered yet."""
from assistant.knowledge import search as search_module
from assistant.tools.registry import Context, Result, tool


@tool(
    name="knowledge.search",
    description=("Searches the documents uploaded to the current assistant project for relevant passages -- not the "
                 "folders on the user's computer (those through a folders.* tool, when listed)."),
    schema={
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "max_hits": {"type": "integer"},
        },
        "required": ["question"],
    },
    role="reader",
    writes=False,
    resource="gpu:embed",
    duration_s=5,
    label="Search knowledge",
    history="Searching your documents …",
)
async def search(ctx: Context, question: str, max_hits: int = 10) -> Result:
    hits = await search_module.search(
        ctx.conn,
        ctx.media,
        question=question,
        project_ids=[ctx.project_id],
        embed_model=ctx.embed_model,
        max_hits=max_hits,
    )

    output = []
    for h in hits:
        stored = ctx.storage.get_file(h.chunk.file_id)
        output.append({
            "chunk_id": h.chunk.id,
            "text": h.chunk.text,
            "location": h.chunk.location,
            "file_id": stored.id,
            "file_name": stored.name,
        })

    summary = (
        f"{len(output)} hit(s) found" if output else "No matching passages found"
    )
    return Result(data={"hits": output}, summary=summary)
