"""Client for the ai-serve GPU services that aren't chat/planning:
TTS, STT, image description, image generation/editing/style transfer (ComfyUI), embeddings
(bge-m3), OCR/document understanding (NuExtract3). Kept apart from llm.py,
which has a different concern (chat/planning vs. media/knowledge).

Speech, transcription, image description and embeddings use ai-serve's frozen OpenAI-compatible
API (its docs/contracts/v1.md), so they keep working across ai-serve versions:
- POST /v1/audio/speech             -> the audio bytes (response_format "wav"; extension `language`)
- POST /v1/audio/transcriptions     -> {"text": "..."} (multipart `file`, response_format "json")
- POST /v1/chat/completions         -> image description: the vision model with the picture as a data URL
                                       (the gateway loads the model with its mmproj -- checked live 2026-12-11)
- POST /v1/embeddings               -> {"data": [{"embedding": [...]}], ...}; 1024 dimensions for bge-m3.

- POST /v1/images/generations      -> {"data": [{"b64_json": "..."}]}; extension `loras` [{name, strength}]
- POST /v1/images/edits            -> the same; multipart, `task` edit | style (`reference` = the style picture),
                                       `loras` as JSON text
- GET  /v1/images/loras            -> {"data": [{"name", "provider", "models"?, "base_model"?, "description"?,
                                        "trigger_words"?}]} -- "description" marks, among other things,
                                        "Adult/NSFW" LoRAs; `models` = the image models it was made for.
                                       LoRAs work only with models whose /v1/images/models row says loras: true
                                       (Z-Image Turbo, ERNIE Turbo, the Qwen-Image-Edit 2511 models).

OCR still uses ai-serve's dashboard API, which /v1 has no equivalent for yet (OCR modes):
- POST /api/ocr                     -> synchronous: {"status": "completed"|"failed", "content": "..."|null,
                                         "parsed": <Any>|null, "parse_error": "..."|null, "error": "..."|null}
Tests: tests/test_gateway_media_client.py (a faked gateway).
"""
import base64
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx

_MINI_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _image_mime(image: bytes) -> str:
    """The picture's real type for its data URL (the vision model's server decodes by it)."""
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    if image[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/png"


# the edit models' own default instruction for a style transfer without a prompt (ai-serve-image's)
_STYLE_PROMPT = ("Apply the artistic style of the second image to the first image, keeping the composition and "
                 "content of the first image.")


def _first_image(answer: dict) -> bytes:
    """The picture of an OpenAI images answer ({data: [{b64_json}]})."""
    return base64.b64decode(answer["data"][0]["b64_json"])


def model_setting(variable: str, fallback: str) -> str:
    """A model name from the environment (ASSISTANT_*_MODEL), else the fallback."""
    return (os.environ.get(variable) or "").strip() or fallback


def default_gateway_url() -> str:
    """The ai-serve gateway: `AI_SERVE_URL` (set by ai-serve for the apps it starts), else the local default."""
    return (os.environ.get("AI_SERVE_URL") or "http://localhost:8030").rstrip("/")


# {"name": <file name as reported by GET /v1/images/loras>, "strength": <float>}
LoraSpec = dict

# {"name": ..., "base_model": ..., "description": ..., "trigger_words": ...?} -- one entry
# of GET /v1/images/loras, see the module docstring above.
LoraEntry = dict


class MediaClient(Protocol):
    async def speak(self, text: str, language: str = "en") -> bytes: ...
    async def transcribe(self, audio: bytes) -> str: ...
    async def embed(self, text: str) -> list[float]: ...
    async def describe_image(self, image: bytes, question: str) -> str: ...
    async def list_loras(self) -> list[LoraEntry]: ...

    async def document_ocr(
        self,
        images: list[bytes],
        mode: str = "markdown",
        template: str | None = None,
        system_prompt: str | None = None,
        instructions: str | None = None,
    ) -> dict: ...

    async def generate_image(
        self,
        prompt: str,
        loras: list[LoraSpec] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> bytes: ...

    async def edit_image(
        self,
        image: bytes,
        prompt: str,
        loras: list[LoraSpec] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> bytes: ...

    async def style_transfer(
        self,
        content_image: bytes,
        style_image: bytes,
        prompt: str | None = None,
        loras: list[LoraSpec] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> bytes: ...


@dataclass
class FakeMediaClient:
    tts_answer: bytes = b"RIFF....FAKEWAVE"
    stt_answer: str = "(FakeMediaClient transcript)"
    image_answer: bytes = field(default_factory=lambda: _MINI_PNG)
    embed_answer: list[float] | None = None
    description_answer: str = "(FakeMediaClient image description)"
    ocr_answer: dict = field(
        default_factory=lambda: {
            "content": "(FakeMediaClient OCR markdown)", "parsed": None, "parse_error": None,
        }
    )
    lora_list_answer: list[LoraEntry] = field(
        default_factory=lambda: [
            {
                "name": "folder/fake-lora-1.safetensors", "base_model": "z-image-turbo",
                "description": "(FakeMediaClient style 1)",
            },
            {
                "name": "folder/fake-lora-2.safetensors", "base_model": "z-image-turbo",
                "description": "(FakeMediaClient style 2)",
            },
        ]
    )
    calls: list[tuple[str, dict]] = field(default_factory=list, init=False)

    async def speak(self, text: str, language: str = "en") -> bytes:
        self.calls.append(("speak", {"text": text, "language": language}))
        return self.tts_answer

    async def transcribe(self, audio: bytes) -> str:
        self.calls.append(("transcribe", {"audio": audio}))
        return self.stt_answer

    async def embed(self, text: str) -> list[float]:
        self.calls.append(("embed", {"text": text}))
        if self.embed_answer is not None:
            return self.embed_answer
        # Deterministic 1024-dim vector that depends on the text -- different
        # texts give different (but reproducible) fake vectors, more useful for
        # hybrid search tests than one vector for every text.
        seed = sum(text.encode("utf-8")) or 1
        return [((seed * (i + 1)) % 997) / 997 for i in range(1024)]

    async def generate_image(self, prompt: str, loras=None, progress=None) -> bytes:
        self.calls.append(("generate_image", {"prompt": prompt, "loras": loras}))
        return self.image_answer

    async def edit_image(self, image: bytes, prompt: str, loras=None, progress=None) -> bytes:
        self.calls.append(("edit_image", {"image": image, "prompt": prompt, "loras": loras}))
        return self.image_answer

    async def style_transfer(
        self, content_image: bytes, style_image: bytes, prompt: str | None = None, loras=None, progress=None
    ) -> bytes:
        self.calls.append((
            "style_transfer",
            {"content_image": content_image, "style_image": style_image, "prompt": prompt, "loras": loras},
        ))
        return self.image_answer

    async def describe_image(self, image: bytes, question: str) -> str:
        self.calls.append(("describe_image", {"image": image, "question": question}))
        return self.description_answer

    async def document_ocr(
        self,
        images: list[bytes],
        mode: str = "markdown",
        template: str | None = None,
        system_prompt: str | None = None,
        instructions: str | None = None,
    ) -> dict:
        self.calls.append((
            "document_ocr",
            {
                "images": images,
                "mode": mode,
                "template": template,
                "system_prompt": system_prompt,
                "instructions": instructions,
            },
        ))
        return self.ocr_answer

    async def list_loras(self) -> list[LoraEntry]:
        self.calls.append(("list_loras", {}))
        return self.lora_list_answer


@dataclass
class GatewayMediaClient:
    gateway_url: str = field(default_factory=default_gateway_url)
    # models: environment variables (README "Models"), else what the gateway serves by default
    image_model: str = field(default_factory=lambda: model_setting("ASSISTANT_IMAGE_MODEL", "z-image-turbo"))
    edit_model: str = field(default_factory=lambda: model_setting("ASSISTANT_EDIT_MODEL", "qwen-edit-2511"))
    style_transfer_model: str = field(
        default_factory=lambda: model_setting("ASSISTANT_STYLE_MODEL", "qwen-edit-2511"))
    embed_model: str = field(default_factory=lambda: model_setting("ASSISTANT_EMBED_MODEL", "bge-m3-Q8_0.gguf"))
    vision_model: str = field(default_factory=lambda: model_setting("ASSISTANT_VISION_MODEL", "default"))
    tts_model: str = field(default_factory=lambda: model_setting("ASSISTANT_TTS_MODEL", "default"))
    tts_voice: str = field(default_factory=lambda: model_setting("ASSISTANT_TTS_VOICE", ""))
    stt_model: str = field(default_factory=lambda: model_setting("ASSISTANT_STT_MODEL", "whisper-1"))
    timeout_s: float = 300.0     # one picture, ComfyUI's start included
    transport: httpx.AsyncBaseTransport | None = None     # tests put a fake gateway here

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=None, transport=self.transport)

    async def embed(self, text: str) -> list[float]:
        async with self._client() as client:
            resp = await client.post(
                f"{self.gateway_url}/v1/embeddings",
                json={"model": self.embed_model, "input": text, "encoding_format": "float"},
            )
            resp.raise_for_status()
            data = resp.json()
        return data["data"][0]["embedding"]

    async def speak(self, text: str, language: str = "en") -> bytes:
        async with self._client() as client:
            resp = await client.post(
                f"{self.gateway_url}/v1/audio/speech",
                json={"model": self.tts_model, "input": text, "voice": self.tts_voice,
                      "response_format": "wav", "language": language},
            )
            resp.raise_for_status()
            return resp.content

    async def transcribe(self, audio: bytes) -> str:
        async with self._client() as client:
            resp = await client.post(
                f"{self.gateway_url}/v1/audio/transcriptions",
                files={"file": ("audio", audio, "application/octet-stream")},
                data={"model": self.stt_model, "response_format": "json"},
            )
            resp.raise_for_status()
            return resp.json()["text"]

    async def generate_image(self, prompt: str, loras=None, progress=None) -> bytes:
        payload = {"prompt": prompt, "model": self.image_model}
        if loras:
            payload["loras"] = loras
        if progress is not None:
            progress("Generating image …")
        async with self._client() as client:
            resp = await client.post(f"{self.gateway_url}/v1/images/generations", json=payload,
                                     timeout=self.timeout_s)
            resp.raise_for_status()
            return _first_image(resp.json())

    async def edit_image(self, image: bytes, prompt: str, loras=None, progress=None) -> bytes:
        return await self._edit("edit", self.edit_model, image, prompt, loras=loras, progress=progress)

    async def style_transfer(
        self, content_image: bytes, style_image: bytes, prompt: str | None = None, loras=None, progress=None
    ) -> bytes:
        return await self._edit("style", self.style_transfer_model, content_image, prompt or _STYLE_PROMPT,
                                reference=style_image, loras=loras, progress=progress)

    async def _edit(self, task: str, model: str, image: bytes, prompt: str, reference: bytes | None = None,
                    loras=None, progress=None) -> bytes:
        data = {"task": task, "model": model, "prompt": prompt}
        if loras:
            data["loras"] = json.dumps(loras)
        files = [("image", ("image", image, _image_mime(image)))]
        if reference is not None:
            files.append(("reference", ("reference", reference, _image_mime(reference))))
        if progress is not None:
            progress("Generating image …")
        async with self._client() as client:
            resp = await client.post(f"{self.gateway_url}/v1/images/edits", data=data, files=files,
                                     timeout=self.timeout_s)
            resp.raise_for_status()
            return _first_image(resp.json())

    async def describe_image(self, image: bytes, question: str) -> str:
        b64 = base64.b64encode(image).decode("ascii")
        payload = {
            "model": self.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{_image_mime(image)};base64,{b64}"}},
                        {"type": "text", "text": question},
                    ],
                }
            ],
        }
        async with self._client() as client:
            resp = await client.post(f"{self.gateway_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def document_ocr(
        self,
        images: list[bytes],
        mode: str = "markdown",
        template: str | None = None,
        system_prompt: str | None = None,
        instructions: str | None = None,
    ) -> dict:
        payload = {
            "images_base64": [base64.b64encode(b).decode("ascii") for b in images],
            "mode": mode,
        }
        if template:
            payload["template"] = template
        if system_prompt:
            payload["system_prompt"] = system_prompt
        if instructions:
            # A field of its own, added to system_prompt -- per ai-serve it only
            # takes effect in mode="structured" (see tools/document.py: only set there).
            payload["instructions"] = instructions
        async with self._client() as client:
            resp = await client.post(f"{self.gateway_url}/api/ocr", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return {
            "content": data.get("content"),
            "parsed": data.get("parsed"),
            "parse_error": data.get("parse_error"),
        }

    async def list_loras(self) -> list[LoraEntry]:
        async with self._client() as client:
            resp = await client.get(f"{self.gateway_url}/v1/images/loras")
            resp.raise_for_status()
            return resp.json()["data"]
