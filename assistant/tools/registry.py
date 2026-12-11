"""Tool registry. A single global register -- no configuration choice in the user interface."""
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from assistant.media_client import MediaClient
from assistant.storage import Storage, StoredFile

if TYPE_CHECKING:
    from assistant.llm import LLM

ROLES = {"reader", "editor", "owner"}
ALLOWED_RESOURCES = {
    "none", "gpu:image", "gpu:chat", "gpu:embed", "gpu:stt", "gpu:tts", "gpu:vision", "gpu:ocr", "net",
}


@dataclass
class Context:
    storage: Storage
    project_id: str
    media: MediaClient
    conn: sqlite3.Connection
    embed_model: str
    progress: Callable[[str], None] | None = None
    # Chat LLM for tools that must produce free text (e.g. text.summarize) --
    # media is only for media/vision. Optional with default None, so existing
    # Context constructions without an LLM need stay unchanged.
    llm: "LLM | None" = None
    # For tools that need the job's goal or earlier chat messages
    # (e.g. text.summarize_chat) -- optional, same backwards-compatibility
    # pattern as llm above.
    goal: str | None = None
    thread_context: str | None = None
    # For tools that want to reference exact, unchanged data from an earlier
    # successful step of the SAME job instead of letting the model type it
    # again (e.g. table.create_csv). List of {"ordinal", "tool", "data"},
    # only for status="done".
    previous_results: list[dict] | None = None
    # the job this step belongs to (tools of other plugins show their "asks first" question in its card)
    job_id: str | None = None

    def report(self, text: str) -> None:
        if self.progress is not None:
            self.progress(text)

    def unique_name(self, base: str, extension: str) -> str:
        slug = re.sub(r"[^\w\-]+", "-", base.strip()).strip("-") or "file"
        return f"{slug}-{uuid.uuid4().hex[:6]}{extension}"


def result_by_ordinal(previous_results: list[dict] | None, ordinal: int) -> dict | None:
    # Shared lookup for every tool that references an earlier step of the SAME
    # job by ordinal (table.create_csv, document.write/create_pdf/create_html --
    # source_step_ordinal(s)). Returns only None, no error -- the callers decide
    # themselves with which (tool-specific) message a missing match should
    # surface loudly.
    return next((r for r in (previous_results or []) if r["ordinal"] == ordinal), None)


def ordinal_not_found_message(ordinal: int) -> str:
    # Found live: a follow-up message in the same chat, but a NEW job, tried
    # repeatedly (up to 3x, sometimes until the stagnation pause) to reference
    # ordinals from the PREVIOUS job -- but source_step_ordinal(s) counts anew
    # per job (ctx.previous_results is job-local, see Context above). The
    # earlier, purely generic message ("No finished step with ordinal=X
    # found.") said neither WHY this fails nor WHAT to do instead -- a model
    # therefore blindly tried further ordinals instead of recognising the
    # cause. Shared, ACTIONABLE message for all callers (table.create_csv,
    # table.compute, document.write/create_pdf/create_html).
    return (
        f"No finished step with ordinal={ordinal} found. Ordinals count anew "
        "per job -- an earlier, already finished job in the same chat does NOT "
        "count here, even if its steps once had ordinal="
        f"{ordinal} in this chat's history. If you refer to an earlier job, give the needed "
        "figures/facts directly in the text instead (you already know them from the chat "
        "history so far) -- or leave source_step_ordinal(s) out of this call entirely."
    )


def tabular_data(data: Any) -> list[dict] | None:
    # Shared unpacker for every tool that wants to take over a list of rows
    # from an earlier step via source_step_ordinal (table.create_csv,
    # table.compute). Result.data of list-shaped tools is almost never a bare
    # list but a list under EXACTLY ONE named key (document.ocr:
    # {"result": [...]}, knowledge.search: {"hits": [...]}) -- a plain
    # isinstance(data, list) check would refuse both although they actually
    # fit. Found live: exactly this was missing when table.compute tried to
    # take over OCR values structurally instead of retyping them from the
    # history text.
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and len(data) == 1:
        (only_value,) = data.values()
        if isinstance(only_value, list):
            return only_value
    return None


@dataclass
class Result:
    artifacts: list[StoredFile] = field(default_factory=list)
    summary: str = ""
    # For tools whose result is not a file (e.g. knowledge.search) --
    # structured data for the job card, no free-text constraint.
    data: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    schema: dict[str, Any]
    function: Callable[..., Result]
    role: str = "reader"
    writes: bool = False
    resource: str = "none"
    duration_s: int = 5
    label: str = ""
    history: str = ""


_REGISTRY: dict[str, ToolDefinition] = {}


def tool(
    *,
    name: str,
    description: str,
    schema: dict[str, Any],
    role: str = "reader",
    writes: bool = False,
    resource: str = "none",
    duration_s: int = 5,
    label: str | None = None,
    history: str | None = None,
):
    def decorator(function: Callable[..., Result]) -> Callable[..., Result]:
        definition = ToolDefinition(
            name=name,
            description=description,
            schema=schema,
            function=function,
            role=role,
            writes=writes,
            resource=resource,
            duration_s=duration_s,
            label=label or name,
            history=history or f"Running {name} …",
        )
        _REGISTRY[name] = definition
        return function

    return decorator


def get(name: str) -> ToolDefinition:
    return _REGISTRY[name]


def all() -> list[ToolDefinition]:
    return list(_REGISTRY.values())


def check_contract(definition: ToolDefinition) -> None:
    """The registry contract (invariant: every registered tool is complete and consistent)."""
    assert "." in definition.name, f"Tool name without namespace: {definition.name!r}"
    assert definition.description.strip(), f"{definition.name}: empty description"
    assert definition.schema.get("type") == "object", f"{definition.name}: schema must be type=object"
    assert definition.role in ROLES, f"{definition.name}: unknown role {definition.role!r}"
    assert definition.label and definition.history, f"{definition.name}: UI texts missing"
    assert not definition.writes or definition.role != "reader", f"{definition.name}: writes=True but role=reader"
    assert definition.resource in ALLOWED_RESOURCES, f"{definition.name}: unknown resource {definition.resource!r}"


def register(definition: ToolDefinition) -> None:
    """A tool made at run time (tools of other plugins through the gateway: assistant/tools/hub.py)."""
    _REGISTRY[definition.name] = definition


def unregister_where(predicate: Callable[[ToolDefinition], bool]) -> None:
    for name in [n for n, d in _REGISTRY.items() if predicate(d)]:
        del _REGISTRY[name]
