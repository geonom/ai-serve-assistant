"""The assistant against ai-serve's own rules (ai-serve docs/contracts/plugins.md): the manifest is valid for the
gateway, and every job answer -- queued, running, waiting for a person, done with files, cancelled -- is read by the
gateway's normalize_job completely, with files below this plugin's own job path.

The rules come from a checkout of ai-serve: AI_SERVE_CORE (the CI checks it out), else ../ai-serve-ui or ../ai-serve
next to this plugin. Without one the test is skipped."""
import asyncio
import importlib.util
import json
import os
import pathlib
import sys

import pytest

from assistant import jobs
from assistant.llm import Intent

HERE = pathlib.Path(__file__).resolve().parent.parent


def _core():
    for c in (os.environ.get("AI_SERVE_CORE"), HERE.parent / "ai-serve-ui", HERE.parent / "ai-serve"):
        if c and (pathlib.Path(c) / "backend" / "plugins" / "contracts.py").is_file():
            return pathlib.Path(c)
    return None


CORE = _core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no ai-serve checkout (AI_SERVE_CORE) to take the rules from")
MANIFEST = json.loads((HERE / "llama-serve.service.json").read_text())


def _contracts():
    spec = importlib.util.spec_from_file_location("ai_serve_plugin_contracts", CORE / "backend/plugins/contracts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_manifest_declares_the_assistant():
    C = _contracts()
    provides = C.parse_provides(MANIFEST["provides"])
    assert set(provides) == {"assistant"} and provides["assistant"].gpu == "none"


async def test_every_job_answer_is_read_completely(client, conn, fake_llm):
    C = _contracts()
    jobs_path = MANIFEST["provides"]["assistant"]["jobs"]

    class Chart(dict):
        def get(self, key, default=None):
            def script(history):
                if not history:
                    return Intent(kind="tool", reason="chart", tool="chart.bar",
                                  arguments={"title": "Sales", "categories": ["a", "b"], "values": [1, 2]})
                return Intent(kind="done", reason="done", summary="Here is the chart.")
            return script
    fake_llm.intents = Chart()
    r = await client.post(jobs_path, json={"goal": "Chart the sales"})
    raw = r.json()
    assert r.status_code == 202 and C._JOB_ID.match(raw["id"])
    seen = set()
    for _ in range(300):
        raw = (await client.get(f"{jobs_path}/{raw['id']}")).json()
        st = C.normalize_job(raw)
        seen.add(st["status"])
        if st["status"] in ("done", "failed"):
            break
        await asyncio.sleep(0.01)
    assert st["status"] == "done" and st["result"]["text"] == "Here is the chart."
    assert [f["name"] for f in st["result"]["files"]] == [f["name"] for f in raw["result"]["files"]]
    assert all(f["url"].startswith(f"{jobs_path}/{st['id']}/") for f in st["result"]["files"])
    assert st["result"]["data"]["steps"][0]["tool"] == "chart.bar"

    other = (await client.post(jobs_path, json={"goal": "wait"})).json()["id"]
    jobs.set_status(conn, other, "awaiting_confirmation")
    waiting = C.normalize_job((await client.get(f"{jobs_path}/{other}")).json())
    assert waiting["status"] == "running" and "waiting for a person" in waiting["message"]
    cancelled = C.normalize_job((await client.post(f"{jobs_path}/{other}/cancel")).json())
    assert cancelled["status"] == "cancelled"
