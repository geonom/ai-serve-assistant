"""SQLite connection and schema."""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('personal', 'shared')),
    created_at TEXT NOT NULL,
    archived_at TEXT,
    description TEXT,
    -- Project colour set by hand (#rrggbb, from an <input type="color">),
    -- NULL = a stable default derived from the project id (see
    -- assistant/projects.py::effective_color). For databases created before
    -- this column, see _add_missing_columns() below -- CREATE TABLE IF NOT
    -- EXISTS never adds columns to existing tables.
    color TEXT
);

CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    mime TEXT,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('upload', 'generated')),
    created_at TEXT NOT NULL,
    indexed_at TEXT,
    in_inbox INTEGER NOT NULL DEFAULT 0,
    archived_at TEXT,
    -- size/sha256 always mirror the current version (see file_versions
    -- below) -- denormalised so existing readers keep working without a join
    -- (files a tool generated itself can be updated with versions).
    current_version INTEGER NOT NULL DEFAULT 1,
    -- Audio/video only (AUDIO_VIDEO_MIMES): the automatically generated
    -- transcript in canonical, unsplit form -- doc_chunks hold the same text
    -- only overlapping/split for chunking (see knowledge/chunking.py), so they
    -- can't serve as the source for display or editing. Editable; a change
    -- re-indexes from this field (knowledge/index.py::update_transcript).
    transcript TEXT,
    UNIQUE (project_id, path, name)
);

CREATE TABLE IF NOT EXISTS file_versions (
    id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL REFERENCES files(id),
    version INTEGER NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (file_id, version)
);

CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    -- NULL/empty means "no chat-specific override" -- then the general value
    -- from settings applies (see threads.py, effective_system_prompt()).
    -- Added to the fixed system prompt in llm.py, never replaces it.
    system_prompt TEXT,
    -- Trash (GDPR Art. 17): NULL = active, set = in the trash.
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    status TEXT NOT NULL CHECK (
        status IN ('awaiting_confirmation', 'running', 'done', 'failed', 'cancelled')
    ),
    goal_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    confirmed_at TEXT,
    finished_at TEXT,
    error TEXT,
    required_tools_json TEXT,
    -- Some goals name an explicit NUMBER of outputs of the same tool (e.g.
    -- "10 pictures") -- required_tools only checks that a tool ran AT LEAST
    -- ONCE, never how often. JSON dict {tool name: required count}, in
    -- addition to required_tools, see job_runner.py.
    required_counts_json TEXT
);

CREATE TABLE IF NOT EXISTS job_steps (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    ordinal INTEGER NOT NULL,
    tool TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('proposed', 'waiting', 'running', 'done', 'failed')),
    reason TEXT,
    result_json TEXT,
    started_at TEXT,
    finished_at TEXT,
    error TEXT,
    -- Found live: a composite promise (e.g. "3 kinds of tree, 2 pictures
    -- each") met the TOTAL but not the split (2/3/1 instead of 2/2/2) --
    -- required_counts alone only checks the sum per tool. category marks which
    -- named part (e.g. "walnut") this single call fulfils, see job_runner.py.
    category TEXT
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    file_id TEXT NOT NULL REFERENCES files(id),
    kind TEXT NOT NULL,
    title TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL REFERENCES files(id),
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    location_json TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedding_model TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunks_fts USING fts5(
    text, chunk_id UNINDEXED, tokenize='unicode61'
);

-- Several users: identity comes only from the gateway's identity check (see
-- assistant/web/auth.py); this schema only records who is a member of which
-- project. Only two roles -- no 'reader', since both member roles may read and
-- write alike, see assistant/users.py.
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    tailscale_login TEXT UNIQUE,
    display_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    deactivated_at TEXT,
    -- Start page: NULL = first visit, shows the onboarding instead of the
    -- dashboard. Set explicitly by a button, no time limit.
    onboarding_seen_at TEXT
);

CREATE TABLE IF NOT EXISTS project_members (
    project_id TEXT NOT NULL REFERENCES projects(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    role TEXT NOT NULL CHECK (role IN ('editor', 'owner')),
    PRIMARY KEY (project_id, user_id)
);

-- A single row, no per-project values. The defaults are the former module
-- constants (MAX_STEPS=20, PLAN_THRESHOLD=5), so nothing changes without a
-- visit to the settings page.
CREATE TABLE IF NOT EXISTS settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    max_steps INTEGER NOT NULL DEFAULT 20,
    plan_threshold INTEGER NOT NULL DEFAULT 5,
    repeat_threshold INTEGER NOT NULL DEFAULT 3,
    -- Text added to the fixed system prompt in llm.py; the default for every
    -- chat without its own override.
    system_prompt TEXT NOT NULL DEFAULT ''
);

-- Trash and permanent deletion (GDPR Art. 17): messages/threads use
-- deleted_at; files/projects reuse archived_at, which does the same job (see
-- assistant/storage.py, assistant/projects.py).
CREATE TABLE IF NOT EXISTS deletions (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('project', 'thread', 'message', 'file')),
    entity_id TEXT NOT NULL,
    project_id TEXT,
    -- Display text, no FK to users.id -- the synthetic bypass users (admin,
    -- "local") have no real users row.
    deleted_by_display TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    reason TEXT
);

-- Start page: activity feed across projects. text is already worded (e.g.
-- "Alice uploaded Report.pdf") instead of type + parameters rendered on
-- reading -- no template per event type needed. Meant as orientation among
-- colleagues, not surveillance.
CREATE TABLE IF NOT EXISTS activities (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    user_id TEXT,
    display_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dashboard_settings (
    user_id TEXT NOT NULL REFERENCES users(id),
    module TEXT NOT NULL CHECK (module IN ('activity', 'projects', 'tasks')),
    visible INTEGER NOT NULL DEFAULT 1,
    position INTEGER NOT NULL,
    PRIMARY KEY (user_id, module)
);

-- Tasks: per project, the personal one too -- "optional" means no on/off
-- column of its own, an empty list simply shows nothing. No two-step trash
-- (unlike files/messages/threads) -- fleeting checklists, no personal data
-- worth a trash, deleting directly is enough.
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    title TEXT NOT NULL,
    done_at TEXT,
    due_at TEXT,
    created_by_display_name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


# Columns to add to a TABLE that already exists in a running database --
# CREATE TABLE IF NOT EXISTS creates new tables without complaint but NEVER
# changes existing ones. Table name -> {column name: SQL type}. Generic on
# purpose, so a future column can use the same mechanism.
_ADDITIVE_COLUMNS = {
    "projects": {"color": "TEXT"},
    # The identity (assistant/web/identity.py): a person's stable id
    "users": {"sub": "TEXT"},
}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDITIVE_COLUMNS.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column, sql_type in columns.items():
            if column not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_sub ON users(sub)")
    conn.execute("INSERT OR IGNORE INTO settings (id) VALUES (1)")
    conn.commit()
    return conn
