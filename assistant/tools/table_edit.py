"""Changing and saving tables: table.edit applies exact operations (set a cell, add/delete rows, add/rename/delete
columns, sort, filter) to a CSV or Excel table; table.export saves a table -- a file or an earlier step's table data
-- as Excel or CSV. Both work without a language model retyping the table: the model says WHAT to change, the code
changes it, so no number can drift. An uploaded file is never overwritten (a new file is made); a table the
assistant made itself gets a new version, the old one stays restorable. Tests: tests/test_tools_table_edit.py."""
from __future__ import annotations

import io
from typing import Any

from assistant.tools.registry import (
    Context, Result, ordinal_not_found_message, result_by_ordinal, tabular_data, tool,
)
from assistant.tools.table import _XLSX_MIME, _convert_value, _csv_text, _read_csv, _read_xlsx

MAX_OPERATIONS = 200
OPERATIONS = ("set", "add_row", "delete_rows", "add_column", "rename_column", "delete_column", "sort", "filter")


def _columns(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for row in rows:
        for key in row:
            if key not in out:
                out.append(key)
    return out


def _load(ctx: Context, file_id: str, sheet: str | None) -> tuple[list[dict], str, str | None]:
    """(rows, "csv" | "xlsx", sheet title)."""
    file = ctx.storage.get_file(file_id)
    content = ctx.storage.read_content(file_id)
    if file.mime == _XLSX_MIME:
        import openpyxl
        title = sheet or openpyxl.load_workbook(io.BytesIO(content), read_only=True).active.title
        return _read_xlsx(content, sheet=sheet), "xlsx", title
    if file.mime in ("text/csv", "text/plain"):
        return _read_csv(content), "csv", None
    raise ValueError(f"only CSV or Excel tables can be edited, not {file.mime!r}")


def _xlsx_bytes(rows: list[dict], sheet_title: str | None) -> bytes:
    import openpyxl
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = (sheet_title or "Table")[:31]
    columns = _columns(rows)
    sheet.append(columns)
    for row in rows:
        sheet.append([row.get(c) for c in columns])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _sort_key(value: Any):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value, "")
    if isinstance(value, str):
        converted = _convert_value(value.strip())
        if isinstance(converted, (int, float)):
            return (0, converted, "")
        return (1, 0, value.lower())
    return (2, 0, "")                    # empty cells last


def _matches(row: dict, where: Any) -> bool:
    if not isinstance(where, dict) or not where:
        raise ValueError('"where" must name at least one column and its value, e.g. {"city": "Kiel"}')
    return all(str(row.get(k, "")) == str(v) for k, v in where.items())


def _need_column(rows: list[dict], name: Any) -> str:
    if name not in _columns(rows):
        raise ValueError(f"there is no column {name!r} -- columns: {', '.join(map(str, _columns(rows)))}")
    return name


def apply(rows: list[dict], operations: Any) -> list[dict]:
    """The operations in order, on a copy; ValueError naming the operation that can't work."""
    if not isinstance(operations, list) or not operations:
        raise ValueError("give at least one operation")
    if len(operations) > MAX_OPERATIONS:
        raise ValueError(f"at most {MAX_OPERATIONS} operations at once")
    rows = [dict(r) for r in rows]
    for n, op in enumerate(operations, 1):
        kind = op.get("op") if isinstance(op, dict) else None
        where = f"operation {n} ({kind})"
        if kind not in OPERATIONS:
            raise ValueError(f"{where}: unknown operation -- use one of {', '.join(OPERATIONS)}")
        try:
            if kind == "set":
                i = op.get("row")
                if not isinstance(i, int) or not 0 <= i < len(rows):
                    raise ValueError(f"row {i} doesn't exist (rows are counted from 0, there are {len(rows)})")
                rows[i][_need_column(rows, op.get("column"))] = op.get("value")
            elif kind == "add_row":
                values = op.get("values")
                if not isinstance(values, dict) or not values:
                    raise ValueError('"values" must be an object {column: value}')
                at = op.get("at", len(rows))
                if not isinstance(at, int) or not 0 <= at <= len(rows):
                    raise ValueError(f"at={at} is outside the table")
                rows.insert(at, dict(values))
            elif kind == "delete_rows":
                if "rows" in op:
                    drop = op["rows"]
                    if not isinstance(drop, list) or not all(isinstance(i, int) and 0 <= i < len(rows) for i in drop):
                        raise ValueError(f'"rows" must list existing row numbers (0 to {len(rows) - 1})')
                    rows = [r for i, r in enumerate(rows) if i not in set(drop)]
                else:
                    rows = [r for r in rows if not _matches(r, op.get("where"))]
            elif kind == "add_column":
                name = op.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError('"name" must be the new column\'s name')
                if name in _columns(rows):
                    raise ValueError(f"column {name!r} exists already")
                for r in rows:
                    r[name] = op.get("value", "")
            elif kind == "rename_column":
                old, new = _need_column(rows, op.get("from")), op.get("to")
                if not isinstance(new, str) or not new.strip():
                    raise ValueError('"to" must be the new name')
                if new in _columns(rows):
                    raise ValueError(f"column {new!r} exists already")
                rows = [{(new if k == old else k): v for k, v in r.items()} for r in rows]
            elif kind == "delete_column":
                name = _need_column(rows, op.get("name"))
                rows = [{k: v for k, v in r.items() if k != name} for r in rows]
            elif kind == "sort":
                by = _need_column(rows, op.get("by"))
                rows.sort(key=lambda r: _sort_key(r.get(by)), reverse=bool(op.get("descending")))
            elif kind == "filter":
                rows = [r for r in rows if _matches(r, op.get("where"))]
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
    return rows


def _save(ctx: Context, rows: list[dict], fmt: str, title: str, sheet_title: str | None,
          update_file_id: str | None):
    if fmt == "xlsx":
        content, mime, ext = _xlsx_bytes(rows, sheet_title), _XLSX_MIME, ".xlsx"
    elif fmt == "csv":
        content, mime, ext = _csv_text(rows).encode("utf-8"), "text/csv", ".csv"
    else:
        raise ValueError('format: "xlsx" or "csv"')
    if update_file_id:
        target = ctx.storage.get_file(update_file_id)
        if target.origin != "generated":
            raise ValueError("an uploaded file is never overwritten -- leave update_file_id out, a new file is made")
        return ctx.storage.update(update_file_id, content=content, mime=mime)
    return ctx.storage.new_file(ctx.project_id, path="", name=ctx.unique_name(title, ext), content=content,
                                origin="generated", mime=mime)


@tool(
    name="table.edit",
    description=(
        "Changes a CSV or Excel table exactly, by operations applied in order -- the table is never retyped, so "
        "no value can change by accident. Operations: "
        '{"op":"set","row":<n>,"column":<name>,"value":<v>} (rows count from 0, without the header); '
        '{"op":"add_row","values":{<column>:<value>,...},"at":<n, optional>}; '
        '{"op":"delete_rows","rows":[<n>,...]} or {"op":"delete_rows","where":{<column>:<value>}}; '
        '{"op":"add_column","name":<name>,"value":<value for every row>}; '
        '{"op":"rename_column","from":<old>,"to":<new>}; {"op":"delete_column","name":<name>}; '
        '{"op":"sort","by":<column>,"descending":<true|false>} (numbers sort as numbers); '
        '{"op":"filter","where":{<column>:<value>}} (keeps only matching rows). '
        "The result is a NEW file (same format, or the one given in format) -- an uploaded table is never "
        "overwritten. To change a table this assistant made itself, also pass update_file_id (its new version, "
        "the old one stays restorable). Look at the table first (files.list, table.compute) if you don't know "
        "its columns."
    ),
    schema={
        "type": "object",
        "properties": {
            "file_id": {"type": "string"},
            "title": {"type": "string"},
            "operations": {"type": "array", "items": {"type": "object"}},
            "sheet": {"type": ["string", "null"]},
            "format": {"type": ["string", "null"], "enum": ["xlsx", "csv", None]},
            "update_file_id": {"type": "string"},
        },
        "required": ["file_id", "title", "operations"],
    },
    role="editor",
    writes=True,
    duration_s=2,
    label="Edit table",
    history="Editing table …",
)
def edit(ctx: Context, file_id: str, title: str, operations: list, sheet: str | None = None,
         format: str | None = None, update_file_id: str | None = None) -> Result:
    rows, source_format, sheet_title = _load(ctx, file_id, sheet)
    rows = apply(rows, operations)
    file = _save(ctx, rows, format or source_format, title, sheet_title, update_file_id)
    verb = "updated" if update_file_id else "saved as a new file"
    return Result(artifacts=[file], summary=f'Table "{title}" {verb}: {len(rows)} rows',
                  data={"rows": len(rows), "columns": _columns(rows)})


@tool(
    name="table.export",
    description=(
        "Saves a table as an Excel file (format xlsx) or CSV: either a table file (file_id) or the table data of "
        "an earlier successful step of THIS job (source_step_ordinal, e.g. a table.compute or document.ocr "
        "result) -- taken over exactly, nothing retyped."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "format": {"type": "string", "enum": ["xlsx", "csv"]},
            "file_id": {"type": ["string", "null"]},
            "source_step_ordinal": {"type": ["integer", "null"]},
            "sheet": {"type": ["string", "null"]},
        },
        "required": ["title", "format"],
    },
    role="editor",
    writes=True,
    duration_s=2,
    label="Export table",
    history="Saving table …",
)
def export(ctx: Context, title: str, format: str, file_id: str | None = None,
           source_step_ordinal: int | None = None, sheet: str | None = None) -> Result:
    if format not in ("xlsx", "csv"):
        raise ValueError('format: "xlsx" or "csv"')
    if (file_id is None) == (source_step_ordinal is None):
        raise ValueError("give either file_id or source_step_ordinal")
    sheet_title = None
    if file_id is not None:
        rows, _, sheet_title = _load(ctx, file_id, sheet)
    else:
        source = result_by_ordinal(ctx.previous_results, source_step_ordinal)
        if source is None:
            raise ValueError(ordinal_not_found_message(source_step_ordinal))
        rows = tabular_data(source["data"])
        if rows is None:
            raise ValueError(f"step {source_step_ordinal} ({source['tool']}) has no table data")
        rows = [r if isinstance(r, dict) else {"value": r} for r in rows]
    file = _save(ctx, rows, format, title, sheet_title or title, None)
    return Result(artifacts=[file], summary=f'Table "{title}" saved as {format.upper()}: {len(rows)} rows',
                  data={"rows": len(rows), "columns": _columns(rows)})
