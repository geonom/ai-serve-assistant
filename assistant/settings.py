"""Globally adjustable safety limits: max_steps (safety net -- a hard job abort), plan_threshold (from how many
promised tools a job pauses before starting so its plan can be looked over), repeat_threshold (from how many
consecutive duplicate refusals a job pauses to recover from stagnation, see job_runner.py) and system_prompt
(additional text appended to the hard-wired system prompt in llm.py, the default for every chat without its own
override -- see threads.py, effective_system_prompt()). A single row, no per-project values."""
import sqlite3
from dataclasses import dataclass

MIN_VALUE = 0
MAX_VALUE = 500  # generous limit against typos (e.g. an empty input or a million)


@dataclass(frozen=True)
class Settings:
    max_steps: int
    plan_threshold: int
    repeat_threshold: int
    system_prompt: str


def get(conn: sqlite3.Connection) -> Settings:
    row = conn.execute(
        "SELECT max_steps, plan_threshold, repeat_threshold, system_prompt "
        "FROM settings WHERE id = 1"
    ).fetchone()
    return Settings(**dict(row))


def update(
    conn: sqlite3.Connection,
    max_steps: int | None = None,
    plan_threshold: int | None = None,
    repeat_threshold: int | None = None,
    system_prompt: str | None = None,
) -> Settings:
    current = get(conn)
    new = Settings(
        max_steps=max_steps if max_steps is not None else current.max_steps,
        plan_threshold=plan_threshold if plan_threshold is not None else current.plan_threshold,
        repeat_threshold=(
            repeat_threshold if repeat_threshold is not None else current.repeat_threshold
        ),
        system_prompt=system_prompt if system_prompt is not None else current.system_prompt,
    )
    for field, value in (
        ("max_steps", new.max_steps),
        ("plan_threshold", new.plan_threshold),
        ("repeat_threshold", new.repeat_threshold),
    ):
        if not (MIN_VALUE <= value <= MAX_VALUE):
            raise ValueError(f"{field}={value} must be between {MIN_VALUE} and {MAX_VALUE}")
    conn.execute(
        "UPDATE settings SET max_steps = ?, plan_threshold = ?, repeat_threshold = ?, "
        "system_prompt = ? WHERE id = 1",
        (new.max_steps, new.plan_threshold, new.repeat_threshold, new.system_prompt),
    )
    conn.commit()
    return get(conn)
