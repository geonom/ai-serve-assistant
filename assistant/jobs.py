"""Job repository."""
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

JOB_STATUS = {"awaiting_confirmation", "running", "done", "failed", "cancelled"}
JOB_STATUS_STARTS_RUNNING = {"running"}
JOB_STATUS_FINISHED = {"done", "failed", "cancelled"}

STEP_STATUS = {"proposed", "waiting", "running", "done", "failed"}
STEP_STATUS_STARTS_RUNNING = {"running"}
STEP_STATUS_FINISHED = {"done", "failed"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Job:
    id: str
    thread_id: str
    project_id: str
    status: str
    goal_json: str
    created_at: str
    started_at: str | None
    confirmed_at: str | None
    finished_at: str | None
    error: str | None
    required_tools_json: str | None
    required_counts_json: str | None


@dataclass(frozen=True)
class JobStep:
    id: str
    job_id: str
    ordinal: int
    tool: str
    arguments_json: str
    status: str
    reason: str | None
    result_json: str | None
    started_at: str | None
    finished_at: str | None
    error: str | None
    category: str | None = None


@dataclass(frozen=True)
class Artifact:
    id: str
    job_id: str
    file_id: str
    kind: str
    title: str


def create(conn: sqlite3.Connection, thread_id: str, project_id: str, goal_json: str) -> Job:
    # The iterative loop knows no steps in advance -- so a job starts right
    # away with status='running' and only pauses on the way, as soon as
    # next_step() proposes an unconfirmed writing step (see job_runner.py).
    job_id = uuid.uuid4().hex
    created_at = _now()
    conn.execute(
        "INSERT INTO jobs (id, thread_id, project_id, status, goal_json, created_at, started_at) "
        "VALUES (?, ?, ?, 'running', ?, ?, ?)",
        (job_id, thread_id, project_id, goal_json, created_at, created_at),
    )
    conn.commit()
    return get(conn, job_id)


def get(conn: sqlite3.Connection, job_id: str) -> Job | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return Job(**dict(row)) if row else None


def jobs_for_thread(conn: sqlite3.Connection, thread_id: str) -> list[Job]:
    rows = conn.execute(
        "SELECT * FROM jobs WHERE thread_id = ? ORDER BY created_at", (thread_id,)
    ).fetchall()
    return [Job(**dict(row)) for row in rows]


def set_status(
    conn: sqlite3.Connection, job_id: str, status: str, error: str | None = None
) -> Job:
    if status not in JOB_STATUS:
        raise ValueError(f"Unknown job status: {status!r}")
    fields: dict[str, str | None] = {"status": status}
    if status in JOB_STATUS_STARTS_RUNNING:
        fields["started_at"] = _now()
    if status in JOB_STATUS_FINISHED:
        fields["finished_at"] = _now()
    if error is not None:
        fields["error"] = error
    clause = ", ".join(f"{column} = ?" for column in fields)
    conn.execute(f"UPDATE jobs SET {clause} WHERE id = ?", (*fields.values(), job_id))
    conn.commit()
    return get(conn, job_id)


def set_confirmed(conn: sqlite3.Connection, job_id: str) -> Job:
    conn.execute("UPDATE jobs SET confirmed_at = ? WHERE id = ?", (_now(), job_id))
    conn.commit()
    return get(conn, job_id)


def add_required_tools(
    conn: sqlite3.Connection, job_id: str, tools: list[str]
) -> Job:
    # Union instead of replace -- a requirement promised once must not vanish
    # again through a later, smaller list (closes the obvious way out of
    # declaring oneself free of a promise just before "done").
    current = get(conn, job_id)
    previous = set(json.loads(current.required_tools_json)) if current.required_tools_json else set()
    union = sorted(previous | set(tools))
    conn.execute(
        "UPDATE jobs SET required_tools_json = ? WHERE id = ?",
        (json.dumps(union, ensure_ascii=False), job_id),
    )
    conn.commit()
    return get(conn, job_id)


def add_required_counts(
    conn: sqlite3.Connection, job_id: str, counts: dict[str, "int | dict[str, int]"]
) -> Job:
    # Same principle as add_required_tools (maximum instead of replace), but
    # a NUMBER per tool instead of mere presence -- covers goals with an
    # explicit count (e.g. "10 pictures") that the at-least-once promise
    # doesn't (found live: 10 asked for, only 2 made, "done" still accepted).
    #
    # The value per tool is either a plain number (the total) OR a dict
    # {category: count} -- found live: a composite promise ("3 kinds of tree,
    # 2 pictures each") was met by the bare total (6) with a lopsided split
    # (2/3/1) that breaks "each 2". For dict values the maximum is taken per
    # category.
    current = get(conn, job_id)
    previous = json.loads(current.required_counts_json) if current.required_counts_json else {}
    merged = dict(previous)
    for name, value in counts.items():
        old = merged.get(name)
        if isinstance(value, dict) and isinstance(old, dict):
            combined = dict(old)
            for category, count in value.items():
                combined[category] = max(combined.get(category, 0), count)
            merged[name] = combined
        elif isinstance(value, dict) or old is None:
            merged[name] = value
        else:
            merged[name] = max(old, value)
    conn.execute(
        "UPDATE jobs SET required_counts_json = ? WHERE id = ?",
        (json.dumps(merged, ensure_ascii=False), job_id),
    )
    conn.commit()
    return get(conn, job_id)


def create_step(
    conn: sqlite3.Connection,
    job_id: str,
    ordinal: int,
    tool: str,
    arguments_json: str,
    status: str = "waiting",
    reason: str | None = None,
    category: str | None = None,
) -> JobStep:
    if status not in STEP_STATUS:
        raise ValueError(f"Unknown step status: {status!r}")
    step_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO job_steps (id, job_id, ordinal, tool, arguments_json, status, reason, category) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (step_id, job_id, ordinal, tool, arguments_json, status, reason, category),
    )
    conn.commit()
    return _get_step(conn, step_id)


def _get_step(conn: sqlite3.Connection, step_id: str) -> JobStep:
    row = conn.execute("SELECT * FROM job_steps WHERE id = ?", (step_id,)).fetchone()
    return JobStep(**dict(row))


def list_steps(conn: sqlite3.Connection, job_id: str) -> list[JobStep]:
    rows = conn.execute(
        "SELECT * FROM job_steps WHERE job_id = ? ORDER BY ordinal", (job_id,)
    ).fetchall()
    return [JobStep(**dict(row)) for row in rows]


def set_step_status(
    conn: sqlite3.Connection,
    step_id: str,
    status: str,
    result_json: str | None = None,
    error: str | None = None,
) -> JobStep:
    if status not in STEP_STATUS:
        raise ValueError(f"Unknown step status: {status!r}")
    fields: dict[str, str | None] = {"status": status}
    if status in STEP_STATUS_STARTS_RUNNING:
        fields["started_at"] = _now()
    if status in STEP_STATUS_FINISHED:
        fields["finished_at"] = _now()
    if result_json is not None:
        fields["result_json"] = result_json
    if error is not None:
        fields["error"] = error
    clause = ", ".join(f"{column} = ?" for column in fields)
    conn.execute(f"UPDATE job_steps SET {clause} WHERE id = ?", (*fields.values(), step_id))
    conn.commit()
    return _get_step(conn, step_id)


def add_artifact(
    conn: sqlite3.Connection, job_id: str, file_id: str, kind: str, title: str
) -> Artifact:
    artifact_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO artifacts (id, job_id, file_id, kind, title) VALUES (?, ?, ?, ?, ?)",
        (artifact_id, job_id, file_id, kind, title),
    )
    conn.commit()
    return Artifact(id=artifact_id, job_id=job_id, file_id=file_id, kind=kind, title=title)


def list_artifacts(conn: sqlite3.Connection, job_id: str) -> list[Artifact]:
    rows = conn.execute("SELECT * FROM artifacts WHERE job_id = ?", (job_id,)).fetchall()
    return [Artifact(**dict(row)) for row in rows]
