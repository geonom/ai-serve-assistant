"""Production entry point: a real SQLite file, real storage, the real gateway clients. `uvicorn assistant.app:app`
starts the app with them -- tests call `assistant.web.app.create_app()` directly with fixtures (tmp_path, FakeLLM).

Data lives in ASSISTANT_DATA (default ~/.local/share/ai-serve-assistant -- never inside the code folder, so an
update or a fresh clone keeps it)."""
import os
from pathlib import Path

from assistant import db
from assistant.llm import GatewayLLM
from assistant.media_client import GatewayMediaClient
from assistant.storage import Storage
from assistant.tools.hub import HubClient
from assistant.web.app import create_app

DATA_PATH = Path(os.environ.get("ASSISTANT_DATA") or Path.home() / ".local" / "share" / "ai-serve-assistant")
DATA_PATH.mkdir(parents=True, exist_ok=True)
(DATA_PATH / "projects").mkdir(exist_ok=True)

conn = db.connect(DATA_PATH / "assistant.db")
storage = Storage(conn, DATA_PATH / "projects")
llm = GatewayLLM()
media = GatewayMediaClient()

# sign-in: the owner at this machine or via Tailscale Serve (assistant/web/auth.py, assistant/web/identity.py)
app = create_app(conn, storage, llm, media, auth_mode="unified", hub=HubClient())
