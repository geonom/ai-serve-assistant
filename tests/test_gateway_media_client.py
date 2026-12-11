"""GatewayMediaClient against a faked gateway: speech, transcription and image description go through ai-serve's
frozen /v1 API (docs/contracts/v1.md in ai-serve), not its dashboard API -- so the assistant works with any ai-serve
that keeps that contract. Images too since 2026-12-11 (/v1/images takes LoRAs and lists them)."""
import base64
import json

import httpx
import pytest

from assistant.media_client import GatewayMediaClient

PNG = b"\x89PNG\r\n\x1a\n" + b"rest"
JPEG = b"\xff\xd8\xff\xe0" + b"rest"


def gateway(answers):
    """{path: (status, json-or-bytes)} -> (client, list of requests seen)."""
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        status, body = answers[request.url.path]
        if isinstance(body, bytes):
            return httpx.Response(status, content=body, headers={"content-type": "audio/wav"})
        return httpx.Response(status, json=body)

    return GatewayMediaClient(gateway_url="http://gw", transport=httpx.MockTransport(handler)), seen


async def test_speak_uses_v1_audio_speech(monkeypatch):
    monkeypatch.delenv("ASSISTANT_TTS_MODEL", raising=False)
    client, seen = gateway({"/v1/audio/speech": (200, b"RIFFwave")})
    audio = await client.speak("Guten Tag", language="de")
    assert audio == b"RIFFwave"
    body = json.loads(seen[0].content)
    assert body["input"] == "Guten Tag" and body["language"] == "de" and body["response_format"] == "wav"
    assert body["model"] == "default" and "voice" in body


async def test_speak_model_and_voice_from_the_environment(monkeypatch):
    monkeypatch.setenv("ASSISTANT_TTS_MODEL", "piper")
    monkeypatch.setenv("ASSISTANT_TTS_VOICE", "synthetic:anna")
    client, seen = gateway({"/v1/audio/speech": (200, b"RIFF")})
    await client.speak("Hi", language="en")
    body = json.loads(seen[0].content)
    assert body["model"] == "piper" and body["voice"] == "synthetic:anna"


async def test_transcribe_uses_v1_audio_transcriptions():
    client, seen = gateway({"/v1/audio/transcriptions": (200, {"text": "hello there"})})
    assert await client.transcribe(b"RIFFaudio") == "hello there"
    req = seen[0]
    assert req.headers["content-type"].startswith("multipart/form-data")
    assert b"RIFFaudio" in req.content and b'name="response_format"' in req.content


async def test_describe_image_goes_through_the_gateway_chat():
    client, seen = gateway({"/v1/chat/completions": (200, {"choices": [{"message": {"content": "A classroom."}}]})})
    client.vision_model = "gemma-vision"
    assert await client.describe_image(JPEG, "What is it?") == "A classroom."
    body = json.loads(seen[0].content)
    assert seen[0].url.host == "gw" and body["model"] == "gemma-vision"
    image_part, text_part = body["messages"][0]["content"]
    assert image_part["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    assert text_part == {"type": "text", "text": "What is it?"}


async def test_describe_image_names_the_real_picture_type():
    client, seen = gateway({"/v1/chat/completions": (200, {"choices": [{"message": {"content": "x"}}]})})
    await client.describe_image(PNG, "?")
    assert json.loads(seen[0].content)["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,")


async def test_a_gateway_error_is_raised():
    client, _ = gateway({"/v1/audio/speech": (503, {"detail": "tts-serve not reachable"})})
    with pytest.raises(httpx.HTTPStatusError):
        await client.speak("x")


async def test_no_dashboard_api_for_speech_transcription_and_vision():
    client, seen = gateway({
        "/v1/audio/speech": (200, b"RIFF"),
        "/v1/audio/transcriptions": (200, {"text": "t"}),
        "/v1/chat/completions": (200, {"choices": [{"message": {"content": "d"}}]}),
    })
    await client.speak("x")
    await client.transcribe(b"a")
    await client.describe_image(PNG, "q")
    assert all(r.url.path.startswith("/v1/") for r in seen)


PNG_B64 = base64.b64encode(PNG).decode()


async def test_generate_image_uses_v1_with_loras():
    client, seen = gateway({"/v1/images/generations": (200, {"created": 1, "data": [{"b64_json": PNG_B64}]})})
    lo = [{"name": "z-image-turbo/pen.safetensors", "strength": 0.7}]
    assert await client.generate_image("a fox", loras=lo) == PNG
    body = json.loads(seen[-1].content)
    assert body == {"prompt": "a fox", "model": "z-image-turbo", "loras": lo}
    await client.generate_image("a fox")
    assert "loras" not in json.loads(seen[-1].content)


async def test_edit_and_style_use_v1_edits_with_loras_as_json():
    client, seen = gateway({"/v1/images/edits": (200, {"created": 1, "data": [{"b64_json": PNG_B64}]})})
    lo = [{"name": "Qwen Image/light.safetensors", "strength": 0.5}]
    assert await client.edit_image(PNG, "brighter", loras=lo) == PNG
    body = seen[-1].content
    assert b'name="task"\r\n\r\nedit' in body and b'name="model"\r\n\r\nqwen-edit-2511' in body
    assert json.dumps(lo).encode() in body and b"brighter" in body
    assert await client.style_transfer(PNG, JPEG) == PNG
    body = seen[-1].content
    assert b'name="task"\r\n\r\nstyle' in body and b'name="reference"' in body and b'name="prompt"' in body
    assert b'name="loras"' not in body


async def test_list_loras_uses_v1():
    rows = [{"name": "a.safetensors", "base_model": "z-image-turbo", "models": ["z-image-turbo"], "provider": "comfyui"}]
    client, seen = gateway({"/v1/images/loras": (200, {"object": "list", "data": rows})})
    assert await client.list_loras() == rows
    assert seen[-1].url.path == "/v1/images/loras"


async def test_an_image_refusal_is_raised():
    client, _ = gateway({"/v1/images/generations": (400, {"detail": "Ideogram 4 takes no LoRAs"})})
    with pytest.raises(httpx.HTTPStatusError):
        await client.generate_image("x", loras=[{"name": "a"}])


async def test_no_dashboard_api_for_images():
    ok = (200, {"created": 1, "data": [{"b64_json": PNG_B64}]})
    client, seen = gateway({"/v1/images/generations": ok, "/v1/images/edits": ok,
                            "/v1/images/loras": (200, {"data": []})})
    await client.generate_image("x")
    await client.edit_image(PNG, "y")
    await client.style_transfer(PNG, PNG, prompt="z")
    await client.list_loras()
    assert all(r.url.path.startswith("/v1/") for r in seen)
