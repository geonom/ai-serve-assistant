from assistant.knowledge import index as index_module
from assistant.knowledge import search as search_module


def _chunk(conn, file_id, ordinal, text, embedding, embedding_model="bge-m3-Q8_0.gguf"):
    return index_module.save_chunk(
        conn, file_id, ordinal=ordinal, text=text, location={"page": ordinal + 1},
        embedding=embedding, embedding_model=embedding_model,
    )


def _txt_file(storage, project, name="doc.txt"):
    return storage.new_file(
        project.id, path="", name=name, content=b"x", origin="upload", mime="text/plain"
    )


async def test_search_ranks_nearest_vector_first(conn, storage, project, fake_media):
    file = _txt_file(storage, project)
    near = [1.0, 0.0, 0.0] + [0.0] * 1021
    far = [0.0, 1.0, 0.0] + [0.0] * 1021
    _chunk(conn, file.id, 0, "distant content without any relation", far)
    _chunk(conn, file.id, 1, "near content, semantically fitting", near)
    fake_media.embed_answer = [1.0, 0.0, 0.0] + [0.0] * 1021

    hits = await search_module.search(
        conn, fake_media, question="arbitrary query", project_ids=[project.id],
        embed_model="bge-m3-Q8_0.gguf",
    )

    assert hits[0].chunk.text == "near content, semantically fitting"


async def test_search_finds_via_full_text_even_with_weak_vector_hit(conn, storage, project, fake_media):
    file = _txt_file(storage, project)
    orthogonal = [0.0, 0.0, 1.0] + [0.0] * 1021
    _chunk(conn, file.id, 0, "The lighthouse stands on the coast", orthogonal)
    fake_media.embed_answer = [1.0, 0.0, 0.0] + [0.0] * 1021  # points away from the stored chunk

    hits = await search_module.search(
        conn, fake_media, question="lighthouse", project_ids=[project.id],
        embed_model="bge-m3-Q8_0.gguf",
    )

    assert any("lighthouse" in h.chunk.text for h in hits)


async def test_search_filters_by_project(conn, storage, project, fake_media):
    from assistant import projects as projects_module

    other_project = projects_module.create(conn, name="Other", kind="personal")
    other_file = _txt_file(storage, other_project, name="other.txt")
    _chunk(conn, other_file.id, 0, "Codeword lemon", [1.0] + [0.0] * 1023)
    fake_media.embed_answer = [1.0] + [0.0] * 1023

    hits = await search_module.search(
        conn, fake_media, question="Codeword", project_ids=[project.id],
        embed_model="bge-m3-Q8_0.gguf",
    )

    assert hits == []


async def test_search_filters_by_embedding_model(conn, storage, project, fake_media):
    file = _txt_file(storage, project)
    _chunk(conn, file.id, 0, "Text with the old model", [1.0] + [0.0] * 1023, embedding_model="old-model.gguf")
    fake_media.embed_answer = [1.0] + [0.0] * 1023

    hits = await search_module.search(
        conn, fake_media, question="Text", project_ids=[project.id],
        embed_model="bge-m3-Q8_0.gguf",
    )

    assert hits == []


async def test_search_without_projects_returns_empty_list(conn, fake_media):
    hits = await search_module.search(
        conn, fake_media, question="x", project_ids=[], embed_model="bge-m3-Q8_0.gguf"
    )
    assert hits == []


async def test_search_without_chunks_returns_empty_list(conn, project, fake_media):
    hits = await search_module.search(
        conn, fake_media, question="x", project_ids=[project.id], embed_model="bge-m3-Q8_0.gguf"
    )
    assert hits == []


async def test_search_respects_max_hits(conn, storage, project, fake_media):
    file = _txt_file(storage, project)
    for i in range(5):
        _chunk(conn, file.id, i, f"Chunk number {i}", [float(i)] + [0.0] * 1023)
    fake_media.embed_answer = [2.0] + [0.0] * 1023

    hits = await search_module.search(
        conn, fake_media, question="Chunk", project_ids=[project.id],
        embed_model="bge-m3-Q8_0.gguf", max_hits=2,
    )

    assert len(hits) == 2
