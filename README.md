# ai-serve-assistant

A personal assistant for [ai-serve](https://github.com/geonom/ai-serve): projects with your files, conversations, and
jobs it works through step by step with ai-serve's models and tools -- in its own page, and for other apps through the
gateway. AGPL-3.0, alpha.

## What it does

- **Talk** in a project's conversations (it is told to answer in the language you write in). The answer starts at
  once -- first words after about a second, measured with Gemma 4 12B on an RTX 3090 -- and only a message that
  needs tools goes through the slower planning step. *Stop* ends an answer, and so does writing again.
- **Jobs**: ask for something bigger ("compare the two reports and write a summary with a table of the differences")
  and it plans, runs one tool after another, checks results and corrects itself. A larger plan waits for your
  "go ahead"; it asks back when something is unclear; it notices when it repeats itself and stops to ask for a hint.
- **Your files**: upload PDFs, Office documents, e-books, audio and video; they are indexed so it can search them and
  quote them word for word (quotes are checked against the source).
- **Tools** it uses: reading documents (OCR), writing documents (Markdown, PDF, HTML), tables (compute, compare,
  edit, export as Excel or CSV -- numbers always come from code, never retyped by the model), charts and diagrams,
  images (make, edit, describe), reading aloud, transcribing, slideshow videos.
- **Tools of other plugins** through ai-serve's tool hub -- e.g. searching and reading the web or downloading a picture ([ai-serve-web](https://github.com/geonom/ai-serve-web))
  or running code ([ai-serve-code](https://github.com/geonom/ai-serve-code)): what you switch on in ai-serve's
  dashboard (*Access & API → Tools for agents*) it can use; a tool that asks first shows its question in the job card
  (*Allow once* / *Decline*).
- **For other apps**: `POST /v1/assistant/jobs {"goal": "...", "files": [...]}` on the gateway gives it a job; the
  answer comes as a job (`result.text`, `result.files`). Jobs from apps land in your project "From other apps".
- **For you alone**: it answers its owner -- at this computer, or through Tailscale Serve with your login -- and
  nobody else.

## Install

```bash
# in your ai-serve folder
./ai-serve plugin add https://github.com/geonom/ai-serve-assistant
./ai-serve restart
```

It appears under *Apps & Services*; open it from there. Data lives in `~/.local/share/ai-serve-assistant`
(`ASSISTANT_DATA`), never in the code folder.

## Models

It uses the gateway's models: by default whatever ai-serve serves as `default`. Set others with environment variables
(in ai-serve's Apps & Services or the shell that starts it):

| Variable | For | Default |
|---|---|---|
| `ASSISTANT_CHAT_MODEL` | planning, talking, writing | `default` |
| `ASSISTANT_VISION_MODEL` | describing images, reading charts | `default` (needs a model with vision) |
| `ASSISTANT_EMBED_MODEL` | searching your files | `bge-m3-Q8_0.gguf` |
| `ASSISTANT_TTS_MODEL`, `ASSISTANT_TTS_VOICE` | reading aloud | `default` (ai-serve's speech engine), no voice |
| `ASSISTANT_STT_MODEL` | transcribing audio and video | `whisper-1` (ai-serve's default engine) |
| `ASSISTANT_IMAGE_MODEL`, `ASSISTANT_EDIT_MODEL`, `ASSISTANT_STYLE_MODEL` | images (ids from `/v1/images/models`) | `z-image-turbo`, `qwen-edit-2511`, `qwen-edit-2511` |

## Tests

`pytest` (no gateway, no models: faked). `evals/` runs real jobs against a real gateway and checks what can be
checked exactly (numbers against ground truth, the tools used, finishing without help) -- see `evals/README.md`.
