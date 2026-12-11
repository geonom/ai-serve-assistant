"""The assistant for other apps (assistant/web/api.py; ai-serve's capability `assistant`): a goal with files becomes a
job in the person's project "From other apps", its answer follows ai-serve's job contract, files come from this
plugin's own paths, and a job can be cancelled."""
import asyncio
import base64

import pytest

from assistant import jobs, projects, threads
from assistant.llm import Intent
from assistant.web import api


async def _until(client, job_id, statuses, rounds=300):
    for _ in range(rounds):
        r = await client.get(f"/api/v1/jobs/{job_id}")
        if r.json()["status"] in statuses:
            return r.json()
        await asyncio.sleep(0.01)
    raise AssertionError(r.json())


async def test_a_goal_with_files_becomes_a_job_in_the_api_project(client, conn):
    data = base64.b64encode(b"region,sales\na,1\nb,2\n").decode()
    r = await client.post("/api/v1/jobs", json={"goal": "Sum the sales",
                                                "files": [{"name": "sales.csv", "data_base64": data}]})
    assert r.status_code == 202 and r.json()["status"] == "queued"
    job = jobs.get(conn, r.json()["id"])
    assert "Sum the sales" in job.goal_json and "[file_id=" in job.goal_json and "sales.csv" in job.goal_json
    assert projects.get(conn, job.project_id).name == api.API_PROJECT
    first = threads.list_messages(conn, job.thread_id)[0]
    assert first.role == "user" and "sales.csv" in first.content
    done = await _until(client, job.id, ("done", "failed"))
    assert set(done) >= {"id", "status", "message", "error", "result"}
    assert done["result"]["data"]["project_id"] == job.project_id


async def test_files_and_text_of_a_finished_job(client, conn, fake_llm):
    import json as _json
    goal_prefix = "Draw a chart"

    class Script:
        def __call__(self, history):
            if not history:
                return Intent(kind="tool", reason="chart", tool="chart.bar",
                              arguments={"title": "Sales", "categories": ["a", "b"], "values": [1, 2]})
            return Intent(kind="done", reason="done", summary="Here is the chart.")

    class AnyGoal(dict):
        def get(self, key, default=None):
            return Script() if key.startswith(goal_prefix) else default
    fake_llm.intents = AnyGoal()
    r = await client.post("/api/v1/jobs", json={"goal": goal_prefix + " of the sales"})
    done = await _until(client, r.json()["id"], ("done", "failed"))
    assert done["status"] == "done", done
    assert done["result"]["text"] == "Here is the chart."
    f = done["result"]["files"][0]
    assert f["url"].startswith(f"/api/v1/jobs/{done['id']}/files/") and f["type"]
    got = await client.get(f["url"])
    assert got.status_code == 200 and got.content
    steps = done["result"]["data"]["steps"]
    assert steps[0]["tool"] == "chart.bar" and steps[0]["status"] == "done"
    other = await client.get(f"/api/v1/jobs/{done['id']}/files/not-a-file")
    assert other.status_code == 404


async def test_the_same_project_is_used_again(client, conn):
    a = (await client.post("/api/v1/jobs", json={"goal": "one"})).json()["id"]
    b = (await client.post("/api/v1/jobs", json={"goal": "two"})).json()["id"]
    assert jobs.get(conn, a).project_id == jobs.get(conn, b).project_id
    assert jobs.get(conn, a).thread_id != jobs.get(conn, b).thread_id


async def test_confirm_plan_skips_the_plan_pause(client, conn):
    r = await client.post("/api/v1/jobs", json={"goal": "x", "confirm_plan": True})
    assert jobs.get(conn, r.json()["id"]).confirmed_at is not None
    r = await client.post("/api/v1/jobs", json={"goal": "y"})
    assert jobs.get(conn, r.json()["id"]).confirmed_at is None


async def test_waiting_jobs_say_so_and_can_be_cancelled(client, conn):
    r = await client.post("/api/v1/jobs", json={"goal": "wait"})
    job_id = r.json()["id"]
    await _until(client, job_id, ("done", "failed", "running"))
    jobs.set_status(conn, job_id, "awaiting_confirmation")
    view = (await client.get(f"/api/v1/jobs/{job_id}")).json()
    assert view["status"] == "running" and "waiting for a person" in view["message"]
    view = (await client.post(f"/api/v1/jobs/{job_id}/cancel")).json()
    assert view["status"] == "cancelled" and jobs.get(conn, job_id).status == "cancelled"


@pytest.mark.parametrize("body", [
    {}, {"goal": ""}, {"goal": 3}, {"goal": "x", "other": 1}, {"goal": "x", "files": "a"},
    {"goal": "x", "files": [{"name": "a"}]}, {"goal": "x", "files": [{"name": "a", "data_base64": "%%%"}]},
    {"goal": "x", "confirm_plan": "yes"}, [],
])
async def test_bad_requests(client, body):
    assert (await client.post("/api/v1/jobs", json=body)).status_code == 400


async def test_unknown_job(client):
    assert (await client.get("/api/v1/jobs/nope")).status_code == 404


async def test_capabilities_list_the_tools(client):
    tools = (await client.get("/api/v1/capabilities")).json()["tools"]
    assert "document.write" in tools and "knowledge.search" in tools


def test_file_names_are_made_safe():
    assert api._safe_name("Bericht 2025 (final).pdf") == "Bericht 2025 _final_.pdf"
    assert api._safe_name("../../etc/passwd") == "etc_passwd"
    assert api._safe_name("") == "file"
