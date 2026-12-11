"""File tools: archive instead of delete (invariant: "no job deletes a file") and moving as a pure metadata update
(Storage.move)."""
from assistant.tools import table
from assistant.tools.registry import Context, Result, tool


@tool(
    name="files.archive",
    description=(
        "Archives one or more files, e.g. discarded variants. Deletes "
        "nothing -- archived files stay restorable but disappear "
        "from the normal project view."
    ),
    schema={
        "type": "object",
        "properties": {"file_ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["file_ids"],
    },
    role="editor",
    writes=True,
    label="Archive files",
    history="Archiving files …",
)
def archive(ctx: Context, file_ids: list[str]) -> Result:
    for file_id in file_ids:
        ctx.storage.archive(file_id)
    return Result(summary=f"{len(file_ids)} file(s) archived")


@tool(
    name="files.move",
    description="Moves a file to another place within the project.",
    schema={
        "type": "object",
        "properties": {"file_id": {"type": "string"}, "new_path": {"type": "string"}},
        "required": ["file_id", "new_path"],
    },
    role="editor",
    writes=True,
    label="Move file",
    history="Moving file …",
)
def move(ctx: Context, file_id: str, new_path: str) -> Result:
    stored = ctx.storage.move(file_id, new_path)
    return Result(summary=f'"{stored.name}" moved to "{new_path or "/"}"')


@tool(
    name="files.list",
    description=(
        "Lists the files of the current assistant project -- uploaded here or made by jobs (file_id, name, "
        "type). Not the folders on the user's computer: when a folders.* tool is listed, files there are reached "
        "through it. The user names a project file by its name, not by the internal file_id -- ALWAYS call this "
        "first when a goal refers to a project file by name/description and the "
        "real file_id isn't known yet from any earlier step in the history, instead of "
        "guessing or inventing an ID."
    ),
    schema={"type": "object", "properties": {}},
    role="reader",
    writes=False,
    label="List files",
    history="Listing files in the project …",
)
def list_files(ctx: Context) -> Result:
    stored_files = ctx.storage.files_for_project(ctx.project_id)
    entries = []
    for f in stored_files:
        entry = {"file_id": f.id, "name": f.name, "mime": f.mime}
        if f.mime == table._XLSX_MIME:
            # Give the sheet names right here, not only through a tool call
            # of their own -- without them table.compute's sheet parameter
            # can only be guessed (see the general reason for this tool
            # above).
            entry["sheets"] = table._sheet_names(ctx.storage.read_content(f.id))
        entries.append(entry)
    return Result(
        data={"files": entries},
        summary=f"{len(entries)} file(s) found in the project",
    )
