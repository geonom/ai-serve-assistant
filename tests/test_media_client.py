from assistant.media_client import FakeMediaClient

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


async def test_fake_speak_returns_configured_bytes():
    client = FakeMediaClient(tts_answer=b"WAV-CONTENT")

    audio = await client.speak("Hello", language="de")

    assert audio == b"WAV-CONTENT"


async def test_fake_transcribe_returns_configured_text():
    client = FakeMediaClient(stt_answer="A test")

    text = await client.transcribe(b"any-bytes")

    assert text == "A test"


async def test_fake_generate_image_returns_png_bytes():
    client = FakeMediaClient()

    image = await client.generate_image("a red circle")

    assert image.startswith(PNG_MAGIC)


async def test_fake_edit_image_returns_png_bytes():
    client = FakeMediaClient()

    image = await client.edit_image(b"original", "make the sky blue")

    assert image.startswith(PNG_MAGIC)


async def test_fake_style_transfer_returns_png_bytes():
    client = FakeMediaClient()

    image = await client.style_transfer(b"content", b"style", prompt="in the style of Van Gogh")

    assert image.startswith(PNG_MAGIC)


async def test_fake_generate_image_takes_several_loras():
    client = FakeMediaClient()
    loras = [{"name": "a.safetensors", "strength": 0.8}, {"name": "b.safetensors", "strength": 0.5}]

    await client.generate_image("a robot", loras=loras)

    [(_, arguments)] = client.calls
    assert arguments["loras"] == loras


async def test_fake_edit_image_takes_loras():
    client = FakeMediaClient()
    loras = [{"name": "a.safetensors", "strength": 1.0}]

    await client.edit_image(b"original", "x", loras=loras)

    [(_, arguments)] = client.calls
    assert arguments["loras"] == loras


async def test_fake_style_transfer_takes_loras():
    client = FakeMediaClient()
    loras = [{"name": "a.safetensors", "strength": 1.0}]

    await client.style_transfer(b"content", b"style", loras=loras)

    [(_, arguments)] = client.calls
    assert arguments["loras"] == loras


async def test_fake_generate_image_loras_default_is_none():
    client = FakeMediaClient()

    await client.generate_image("x")

    [(_, arguments)] = client.calls
    assert arguments["loras"] is None


async def test_fake_embed_returns_configured_vector():
    client = FakeMediaClient(embed_answer=[0.1, 0.2, 0.3])

    vector = await client.embed("a sentence")

    assert vector == [0.1, 0.2, 0.3]


async def test_fake_embed_default_vector_has_1024_dimensions():
    client = FakeMediaClient()

    vector = await client.embed("a sentence")

    assert len(vector) == 1024


async def test_fake_embed_records_the_text():
    client = FakeMediaClient()

    await client.embed("my text")

    [(name, arguments)] = client.calls
    assert name == "embed"
    assert arguments["text"] == "my text"


async def test_fake_describe_image_returns_configured_text():
    client = FakeMediaClient(description_answer="A bar chart with three bars.")

    text = await client.describe_image(b"imagebytes", question="What does the picture show?")

    assert text == "A bar chart with three bars."


async def test_fake_describe_image_has_a_non_empty_default_text():
    client = FakeMediaClient()

    text = await client.describe_image(b"x", question="?")

    assert text


async def test_fake_describe_image_records_the_question():
    client = FakeMediaClient()

    await client.describe_image(b"bytes", question="What does the picture show?")

    [(name, arguments)] = client.calls
    assert name == "describe_image"
    assert arguments["question"] == "What does the picture show?"


async def test_fake_document_ocr_returns_configured_result():
    client = FakeMediaClient(ocr_answer={"content": "# Title\n\nText", "parsed": None, "parse_error": None})

    result = await client.document_ocr([b"imagebytes"], mode="markdown")

    assert result["content"] == "# Title\n\nText"


async def test_fake_document_ocr_has_a_non_empty_default_result():
    client = FakeMediaClient()

    result = await client.document_ocr([b"x"])

    assert result["content"]


async def test_fake_document_ocr_records_images_mode_and_template():
    client = FakeMediaClient()

    await client.document_ocr([b"a", b"b"], mode="structured", template='{"amount": "number"}')

    [(name, arguments)] = client.calls
    assert name == "document_ocr"
    assert arguments["images"] == [b"a", b"b"]
    assert arguments["mode"] == "structured"
    assert arguments["template"] == '{"amount": "number"}'


async def test_fake_document_ocr_records_system_prompt():
    client = FakeMediaClient()

    await client.document_ocr([b"x"], mode="detect_type", system_prompt="Classify the document type.")

    [(_, arguments)] = client.calls
    assert arguments["system_prompt"] == "Classify the document type."


async def test_fake_document_ocr_system_prompt_default_is_none():
    client = FakeMediaClient()

    await client.document_ocr([b"x"])

    [(_, arguments)] = client.calls
    assert arguments["system_prompt"] is None


async def test_fake_document_ocr_records_instructions():
    # instructions is ai-serve's field for extra instructions in "structured"
    # mode (separate from system_prompt, which replaces the whole system
    # message and would thereby lose NuExtract3's own default task for
    # "structured" -- found live in ai-serve).
    client = FakeMediaClient()

    await client.document_ocr([b"x"], mode="structured", instructions="Only from tables.")

    [(_, arguments)] = client.calls
    assert arguments["instructions"] == "Only from tables."


async def test_fake_document_ocr_instructions_default_is_none():
    client = FakeMediaClient()

    await client.document_ocr([b"x"])

    [(_, arguments)] = client.calls
    assert arguments["instructions"] is None


async def test_fake_list_loras_returns_configured_list():
    # The real API (GET /api/comfyui/loras, checked live) returns structured
    # objects, no longer plain file name strings.
    configured = [
        {"name": "a.safetensors", "base_model": "z-image-turbo", "description": "Style A."},
        {"name": "b.safetensors", "base_model": "z-image-turbo", "description": "Style B."},
    ]
    client = FakeMediaClient(lora_list_answer=configured)

    loras = await client.list_loras()

    assert loras == configured


async def test_fake_list_loras_has_a_non_empty_default_list():
    client = FakeMediaClient()

    loras = await client.list_loras()

    assert len(loras) > 0
    assert all("name" in entry for entry in loras)


async def test_fake_list_loras_records_the_call():
    client = FakeMediaClient()

    await client.list_loras()

    [(name, arguments)] = client.calls
    assert name == "list_loras"
    assert arguments == {}


async def test_fake_records_every_call_by_name():
    client = FakeMediaClient()

    await client.speak("x")
    await client.transcribe(b"y")
    await client.generate_image("z")

    names = [name for name, _ in client.calls]
    assert names == ["speak", "transcribe", "generate_image"]


def test_gateway_url_defaults_to_ai_serve_url(monkeypatch):
    from assistant.media_client import GatewayMediaClient

    monkeypatch.setenv("AI_SERVE_URL", "http://127.0.0.1:9999/")
    assert GatewayMediaClient().gateway_url == "http://127.0.0.1:9999"

    monkeypatch.delenv("AI_SERVE_URL")
    assert GatewayMediaClient().gateway_url == "http://localhost:8030"
