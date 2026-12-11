import pytest

from assistant.tools import registry

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


async def test_generate_stores_png_artifact(ctx, storage):
    result = await registry.get("image.generate").function(
        ctx, title="Runestone", prompt="a runestone in the forest, watercolour"
    )

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


async def test_generate_passes_prompt(ctx, fake_media):
    await registry.get("image.generate").function(ctx, title="X", prompt="a blue circle")

    [(name, arguments)] = fake_media.calls
    assert name == "generate_image"
    assert arguments["prompt"] == "a blue circle"


async def test_generate_passes_loras(ctx, fake_media):
    loras = [{"name": "a.safetensors", "strength": 0.8}, {"name": "b.safetensors", "strength": 0.5}]
    fake_media.lora_list_answer = [{"name": "a.safetensors"}, {"name": "b.safetensors"}]

    await registry.get("image.generate").function(ctx, title="X", prompt="a robot", loras=loras)

    [_, (name, arguments)] = fake_media.calls
    assert name == "generate_image"
    assert arguments["loras"] == loras


async def test_generate_refuses_unknown_lora_name(ctx, fake_media):
    # Found live: the model sometimes used a short label (e.g.
    # "Coloring-Book-LoRA") instead of the exact file name from
    # image.list_loras -- the real ComfyUI gateway only refused that with an
    # expensive, unclear 500 (after GPU time was already spent). A quick,
    # clear check BEFORE the actual call saves that and gives the model a
    # correctable hint at once.
    with pytest.raises(ValueError, match="Coloring-Book-LoRA"):
        await registry.get("image.generate").function(
            ctx, title="X", prompt="a robot", loras=[{"name": "Coloring-Book-LoRA"}],
        )


async def test_generate_without_loras_passes_none(ctx, fake_media):
    await registry.get("image.generate").function(ctx, title="X", prompt="a robot")

    [(_, arguments)] = fake_media.calls
    assert arguments["loras"] is None


async def test_edit_reads_existing_picture_and_stores_new_one(ctx, storage, project, fake_media):
    original = storage.new_file(
        project.id, path="", name="original.png", content=b"original-bytes",
        origin="generated", mime="image/png",
    )

    result = await registry.get("image.edit").function(
        ctx, title="Edited", file_id=original.id, prompt="make the sky blue"
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)
    [(name, arguments)] = fake_media.calls
    assert name == "edit_image"
    assert arguments["image"] == b"original-bytes"
    assert arguments["prompt"] == "make the sky blue"


async def test_edit_unknown_file_raises(ctx):
    with pytest.raises(KeyError):
        await registry.get("image.edit").function(
            ctx, title="X", file_id="does-not-exist", prompt="x"
        )


async def test_edit_passes_loras(ctx, storage, project, fake_media):
    original = storage.new_file(
        project.id, path="", name="a.png", content=b"x", origin="generated", mime="image/png"
    )
    loras = [{"name": "a.safetensors", "strength": 1.0}]
    fake_media.lora_list_answer = [{"name": "a.safetensors"}]

    await registry.get("image.edit").function(
        ctx, title="X", file_id=original.id, prompt="x", loras=loras
    )

    [_, (name, arguments)] = fake_media.calls
    assert name == "edit_image"
    assert arguments["loras"] == loras


async def test_edit_refuses_unknown_lora_name(ctx, storage, project, fake_media):
    original = storage.new_file(
        project.id, path="", name="a.png", content=b"x", origin="generated", mime="image/png"
    )

    with pytest.raises(ValueError, match="not-there"):
        await registry.get("image.edit").function(
            ctx, title="X", file_id=original.id, prompt="x",
            loras=[{"name": "not-there.safetensors"}],
        )


async def test_style_transfer_reads_both_pictures_and_stores_new_one(ctx, storage, project, fake_media):
    content = storage.new_file(
        project.id, path="", name="content.png", content=b"content-bytes", origin="upload", mime="image/png"
    )
    style = storage.new_file(
        project.id, path="", name="style.png", content=b"style-bytes", origin="upload", mime="image/png"
    )

    result = await registry.get("image.style_transfer").function(
        ctx, title="Van Gogh style", content_file_id=content.id, style_file_id=style.id,
        prompt="in the style of Van Gogh",
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)
    [(name, arguments)] = fake_media.calls
    assert name == "style_transfer"
    assert arguments["content_image"] == b"content-bytes"
    assert arguments["style_image"] == b"style-bytes"
    assert arguments["prompt"] == "in the style of Van Gogh"


async def test_style_transfer_passes_loras(ctx, storage, project, fake_media):
    content = storage.new_file(project.id, path="", name="a.png", content=b"a", origin="upload", mime="image/png")
    style = storage.new_file(project.id, path="", name="b.png", content=b"b", origin="upload", mime="image/png")
    loras = [{"name": "a.safetensors", "strength": 1.0}]
    fake_media.lora_list_answer = [{"name": "a.safetensors"}]

    await registry.get("image.style_transfer").function(
        ctx, title="X", content_file_id=content.id, style_file_id=style.id, loras=loras,
    )

    [_, (name, arguments)] = fake_media.calls
    assert name == "style_transfer"
    assert arguments["loras"] == loras


async def test_style_transfer_refuses_unknown_lora_name(ctx, storage, project, fake_media):
    content = storage.new_file(project.id, path="", name="a.png", content=b"a", origin="upload", mime="image/png")
    style = storage.new_file(project.id, path="", name="b.png", content=b"b", origin="upload", mime="image/png")

    with pytest.raises(ValueError, match="not-there"):
        await registry.get("image.style_transfer").function(
            ctx, title="X", content_file_id=content.id, style_file_id=style.id,
            loras=[{"name": "not-there.safetensors"}],
        )


async def test_style_transfer_without_prompt_is_allowed(ctx, storage, project, fake_media):
    content = storage.new_file(project.id, path="", name="a.png", content=b"a", origin="upload", mime="image/png")
    style = storage.new_file(project.id, path="", name="b.png", content=b"b", origin="upload", mime="image/png")

    result = await registry.get("image.style_transfer").function(
        ctx, title="X", content_file_id=content.id, style_file_id=style.id,
    )

    assert result.artifacts[0].mime == "image/png"


async def test_generate_with_update_file_id_raises_version(ctx, storage):
    first = await registry.get("image.generate").function(ctx, title="X", prompt="a circle")

    second = await registry.get("image.generate").function(
        ctx, title="X", prompt="a square", update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


async def test_edit_with_update_file_id_raises_version(ctx, storage, project):
    original = storage.new_file(
        project.id, path="", name="original.png", content=b"original-bytes",
        origin="upload", mime="image/png",
    )
    first = await registry.get("image.edit").function(
        ctx, title="Edited", file_id=original.id, prompt="make the sky blue"
    )

    second = await registry.get("image.edit").function(
        ctx, title="Edited", file_id=original.id, prompt="now a green meadow too",
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


async def test_style_transfer_with_update_file_id_raises_version(ctx, storage, project):
    content = storage.new_file(project.id, path="", name="a.png", content=b"a", origin="upload", mime="image/png")
    style = storage.new_file(project.id, path="", name="b.png", content=b"b", origin="upload", mime="image/png")
    first = await registry.get("image.style_transfer").function(
        ctx, title="X", content_file_id=content.id, style_file_id=style.id,
    )

    second = await registry.get("image.style_transfer").function(
        ctx, title="X", content_file_id=content.id, style_file_id=style.id,
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


def test_image_tools_are_registered_and_writing():
    for name in ["image.generate", "image.edit", "image.style_transfer"]:
        d = registry.get(name)
        assert d.role == "editor"
        assert d.writes is True
        assert d.resource == "gpu:image"


async def test_analyze_returns_answer_in_data(ctx, storage, project, fake_media):
    picture = storage.new_file(
        project.id, path="", name="chart.png", content=b"picturebytes", origin="upload", mime="image/png"
    )
    fake_media.description_answer = "The chart shows three bars: 12, 25, 40."

    result = await registry.get("image.analyze").function(
        ctx, file_id=picture.id, question="Which values does the chart show?"
    )

    assert result.artifacts == []
    assert result.data["answer"] == "The chart shows three bars: 12, 25, 40."


async def test_analyze_passes_picture_bytes_and_question(ctx, storage, project, fake_media):
    picture = storage.new_file(
        project.id, path="", name="a.png", content=b"original-picture-bytes", origin="upload", mime="image/png"
    )

    await registry.get("image.analyze").function(ctx, file_id=picture.id, question="What is this?")

    [(name, arguments)] = fake_media.calls
    assert name == "describe_image"
    assert arguments["image"] == b"original-picture-bytes"
    assert arguments["question"] == "What is this?"


def test_list_loras_is_registered_and_reading():
    d = registry.get("image.list_loras")
    assert d.role == "reader"
    assert d.writes is False


async def test_list_loras_returns_available_loras_in_data(ctx, fake_media):
    configured = [
        {"name": "z-image-turbo/style-a.safetensors", "base_model": "z-image-turbo", "description": "Style A."},
        {"name": "z-image-turbo/style-b.safetensors", "base_model": "z-image-turbo", "description": "Style B."},
    ]
    fake_media.lora_list_answer = configured

    result = await registry.get("image.list_loras").function(ctx)

    assert result.artifacts == []
    assert result.data["loras"] == configured


async def test_list_loras_calls_media_client(ctx, fake_media):
    await registry.get("image.list_loras").function(ctx)

    [(name, arguments)] = fake_media.calls
    assert name == "list_loras"
    assert arguments == {}


async def test_list_loras_filters_by_base_model(ctx, fake_media):
    # Found live: despite correct, structured data (base_model field) the
    # model did not filter reliably by itself -- it picked the first entries
    # of the unfiltered list instead, among them one of another architecture
    # and an adult/NSFW LoRA. A deterministic filter in the tool itself makes
    # "only the ones for X" reliable, however well the model searches the raw
    # data itself.
    fake_media.lora_list_answer = [
        {"name": "a.safetensors", "base_model": "z-image-turbo", "description": "Style A."},
        {"name": "b.safetensors", "base_model": "sdxl", "description": "Another base model."},
        {"name": "c.safetensors", "base_model": "z-image-turbo", "description": "Style C."},
    ]

    result = await registry.get("image.list_loras").function(ctx, base_model="z-image-turbo")

    assert [l["name"] for l in result.data["loras"]] == ["a.safetensors", "c.safetensors"]


async def test_list_loras_without_base_model_returns_all(ctx, fake_media):
    fake_media.lora_list_answer = [
        {"name": "a.safetensors", "base_model": "z-image-turbo", "description": "Style A."},
        {"name": "b.safetensors", "base_model": "sdxl", "description": "Another base model."},
    ]

    result = await registry.get("image.list_loras").function(ctx)

    assert len(result.data["loras"]) == 2


async def test_list_loras_with_unknown_base_model_returns_empty_list(ctx, fake_media):
    fake_media.lora_list_answer = [
        {"name": "a.safetensors", "base_model": "z-image-turbo", "description": "Style A."},
    ]

    result = await registry.get("image.list_loras").function(ctx, base_model="does-not-exist")

    assert result.data["loras"] == []


async def test_analyze_unknown_file_raises(ctx):
    with pytest.raises(KeyError):
        await registry.get("image.analyze").function(ctx, file_id="does-not-exist", question="?")


def test_analyze_is_registered_as_reading():
    d = registry.get("image.analyze")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "gpu:vision"
