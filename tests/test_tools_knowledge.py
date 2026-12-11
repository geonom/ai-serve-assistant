from assistant.knowledge import index as index_module
from assistant.tools import registry


def _txt_file(storage, project, name="doc.txt"):
    return storage.new_file(
        project.id, path="", name=name, content=b"x", origin="upload", mime="text/plain"
    )


async def test_search_returns_hits_in_data(ctx, storage, project, fake_media, conn):
    stored = _txt_file(storage, project)
    vector = [1.0] + [0.0] * 1023
    index_module.save_chunk(
        conn, stored.id, ordinal=0, text="A runestone is an inscribed memorial stone.",
        location={"page": 3}, embedding=vector, embedding_model="bge-m3-Q8_0.gguf",
    )
    fake_media.embed_answer = vector

    result = await registry.get("knowledge.search").function(ctx, question="runestone")

    assert result.artifacts == []
    assert len(result.data["hits"]) == 1
    hit = result.data["hits"][0]
    assert "runestone" in hit["text"]
    assert hit["location"] == {"page": 3}
    assert hit["file_name"] == "doc.txt"
    assert hit["file_id"] == stored.id


async def test_search_without_hits_returns_empty_list(ctx):
    result = await registry.get("knowledge.search").function(ctx, question="nothing there")

    assert result.data["hits"] == []


async def test_search_is_registered_as_reading():
    d = registry.get("knowledge.search")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "gpu:embed"


async def test_search_respects_max_hits(ctx, storage, project, fake_media, conn):
    stored = _txt_file(storage, project)
    for i in range(5):
        index_module.save_chunk(
            conn, stored.id, ordinal=i, text=f"Chunk number {i} about runestones",
            location={"page": i + 1}, embedding=[float(i)] + [0.0] * 1023,
            embedding_model="bge-m3-Q8_0.gguf",
        )
    fake_media.embed_answer = [2.0] + [0.0] * 1023

    result = await registry.get("knowledge.search").function(ctx, question="runestones", max_hits=2)

    assert len(result.data["hits"]) == 2
