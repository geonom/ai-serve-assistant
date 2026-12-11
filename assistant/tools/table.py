"""table.compute: "The assistant must be able to calculate without
calculating." Purely deterministic grouping/aggregation, no language model
call -- every number shown as "computed" must come from here, never be
guessed by text generation.

Read-only (no file result, only data) -- runs without the go-ahead.

file_id (found live): an uploaded CSV/XLSX table could not be used anywhere
before -- only data passed inline worked. CSV values arrive as plain text and
are converted to int/float here where possible; otherwise _numeric_fields
would silently leave them out."""
import csv
import io

from assistant.tools.registry import (
    Context, Result, ordinal_not_found_message, result_by_ordinal, tabular_data, tool,
)

_OPERATIONS = {
    "mean": lambda values: sum(values) / len(values),
    "sum": sum,
    "count": len,
    "min": min,
    "max": max,
}

_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _convert_value(text: str):
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _read_csv(content: bytes) -> list[dict]:
    text = content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    return [{k: _convert_value(v) for k, v in row.items()} for row in rows]


def _find_header_row(rows: list[tuple]) -> int:
    # Found live: real tables (e.g. a dashboard sheet) often have a title row
    # before the actual header row ("Report 2024" instead of column names) --
    # blindly taking row 1 as the header then collects several columns under
    # the key None. The real header row is the first row in which most cells
    # are filled AND text -- unlike a mostly empty title row or a data row
    # (which usually mixes in numbers).
    for i, row in enumerate(rows):
        non_empty = [c for c in row if c is not None]
        if len(non_empty) >= max(2, len(row) // 2) and all(isinstance(c, str) for c in non_empty):
            return i
    return 0


def _read_xlsx(content: bytes, sheet: str | None = None) -> list[dict]:
    import openpyxl

    workbook = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
    if sheet is not None:
        if sheet not in workbook.sheetnames:
            raise ValueError(
                f"Sheet {sheet!r} not found -- available: {workbook.sheetnames}"
            )
        worksheet = workbook[sheet]
    else:
        worksheet = workbook.active
    rows = list(worksheet.iter_rows(values_only=True))
    if not rows:
        return []
    header, *rest = rows[_find_header_row(rows):]
    return [dict(zip(header, row)) for row in rest if any(c is not None for c in row)]


def _sheet_names(content: bytes) -> list[str]:
    import openpyxl

    return openpyxl.load_workbook(io.BytesIO(content), read_only=True).sheetnames


def _csv_text(data: list[dict]) -> str:
    buffer = io.StringIO()
    if data:
        # Found live: not every row necessarily has the same fields (e.g. a
        # computed column only in the last row) -- the column names are the
        # union of ALL rows in order of first appearance; missing fields are
        # left empty instead of crashing the whole call.
        fields: list[str] = []
        for row in data:
            for field in row:
                if field not in fields:
                    fields.append(field)
        writer = csv.DictWriter(buffer, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(data)
    return buffer.getvalue()


def _table_from_file(ctx: Context, file_id: str, sheet: str | None = None) -> list[dict]:
    file = ctx.storage.get_file(file_id)
    content = ctx.storage.read_content(file_id)
    if file.mime == _XLSX_MIME:
        return _read_xlsx(content, sheet=sheet)
    if file.mime in ("text/csv", "text/plain"):
        return _read_csv(content)
    raise ValueError(f"table.compute cannot read this file type: {file.mime!r} (only CSV or XLSX)")


def _table_from_several_files(
    ctx: Context, file_ids: list[str], sheet: str | None = None
) -> list[dict]:
    # Every row gets _source=file name -- allows a direct comparison between
    # the files with group_by="_source", without disturbing the normal
    # grouping by a shared field (e.g. year): _source is non-numeric and is
    # left out by _numeric_fields automatically.
    combined: list[dict] = []
    for file_id in file_ids:
        file = ctx.storage.get_file(file_id)
        for row in _table_from_file(ctx, file_id, sheet=sheet):
            combined.append({**row, "_source": file.name})
    return combined


def _group_key(row: dict, group_by: str) -> str:
    if group_by == "decade":
        # A German table names its year column "jahr" -- both are read.
        year = int(row.get("jahr", row.get("year")))
        decade = (year // 10) * 10
        return f"{decade}s"
    if group_by not in row:
        raise ValueError(
            f"group_by={group_by!r} is not a field in any row "
            # sorted() over str() instead of the raw row.keys(): an XLSX row
            # can contain None as a key (e.g. a title row instead of the real
            # header row, found live) -- sorted() over mixed None/str keys
            # would otherwise crash with a TypeError the model can't read,
            # instead of a usable error message.
            f"(available fields: {sorted(str(k) for k in row.keys())})"
        )
    return str(row[group_by])


def _numeric_fields(data: list[dict], group_by: str) -> list[str]:
    excluded = {group_by, "jahr", "year"}
    fields: list[str] = []
    for row in data:
        for k, v in row.items():
            if k in excluded or not isinstance(v, (int, float)):
                continue
            if k not in fields:
                fields.append(k)
    return fields


@tool(
    name="table.compute",
    description=(
        "Groups structured data and computes figures per group deterministically. Give EXACTLY "
        "ONE of: data (inline as a list of objects, e.g. values you know yourself), "
        "file_id (an existing CSV or XLSX file), file_ids (evaluate/compare several files "
        "together -- every row automatically gets the field _source with the file name, e.g. "
        "group_by=\"_source\" for a direct comparison between the files) or "
        "source_step_ordinal (the ordinal of an earlier, already successful step of THIS job, "
        "see history -- e.g. a document.ocr or knowledge.search result whose rows are taken over "
        "unchanged instead of copying them yourself). For XLSX files with several sheets also "
        "pass sheet (exact sheet name, see files.list) -- without sheet only the active sheet is "
        "read. For an uploaded table use file_id/file_ids, for values from an earlier tool step "
        "source_step_ordinal -- in BOTH cases NEVER guess the content or copy it by hand, that is "
        "exactly the source of errors these options are meant to avoid. NEVER call this tool "
        "with estimated, guessed or placeholder values (e.g. 0 as a \"gap filler, will be "
        "corrected later\") -- wait until the actual values are known from a previous reading "
        "step before you compute.\n"
        "For a before/after or year-on-year comparison per category (e.g. 2020 vs. 2025 per "
        "industry) NEVER put both points in time into separate ROWS with a SHARED number field "
        "and only group by the category -- so NOT something like "
        "[{\"year\": 2020, \"industry\": \"Administration\", \"rate\": 35}, {\"year\": 2025, "
        "\"industry\": \"Administration\", \"rate\": 48}] with group_by=\"industry\": an "
        "aggregation like mean/sum then fuses exactly the two values that must stay separate "
        "into a meaningless blend (35 and 48 would become a mean of 41.5 -- neither 2020 nor "
        "2025, and a later table.compare call would silently take over this blend as a wrong "
        "base value). For a comparison instead create ONE row PER category with TWO SEPARATE "
        "fields, e.g. [{\"industry\": \"Administration\", \"rate_2020\": 35, \"rate_2025\": 48}] "
        "-- that way each point in time stays its own field, independent of group_by/operations, "
        "and both values can be passed directly (without this tool) to table.compare."
    ),
    schema={
        "type": "object",
        "properties": {
            "data": {"type": "array", "items": {"type": "object"}},
            "file_id": {"type": "string"},
            "file_ids": {"type": "array", "items": {"type": "string"}},
            "source_step_ordinal": {"type": ["integer", "null"]},
            "sheet": {"type": "string"},
            "group_by": {"type": "string"},
            "operations": {
                "type": "array",
                "items": {"type": "string", "enum": sorted(_OPERATIONS)},
            },
        },
        "required": ["group_by", "operations"],
    },
    role="reader",
    writes=False,
    resource="none",
    duration_s=2,
    label="Compute table",
    history="Computing figures …",
)
def compute(
    ctx: Context,
    group_by: str,
    operations: list[str],
    data: list[dict] | None = None,
    file_id: str | None = None,
    file_ids: list[str] | None = None,
    source_step_ordinal: int | None = None,
    sheet: str | None = None,
) -> Result:
    given = [x is not None for x in (data, file_id, file_ids, source_step_ordinal)]
    if sum(given) != 1:
        raise ValueError(
            "Give exactly one of data, file_id, file_ids or source_step_ordinal, "
            "not several or none"
        )
    if data is None:
        if file_id is not None:
            data = _table_from_file(ctx, file_id, sheet=sheet)
        elif file_ids is not None:
            data = _table_from_several_files(ctx, file_ids, sheet=sheet)
        else:
            # Deterministic reuse instead of delegating to a language model
            # (as in table.create_csv): take values from an earlier step
            # (above all document.ocr) over exactly instead of copying them
            # anew from the history text, which is shortened for readability.
            source = result_by_ordinal(ctx.previous_results, source_step_ordinal)
            if source is None:
                raise ValueError(ordinal_not_found_message(source_step_ordinal))
            data = tabular_data(source["data"])
            if data is None:
                raise ValueError(
                    f"Step {source_step_ordinal} ({source['tool']}) has no "
                    "tabular data -- source_step_ordinal doesn't fit here."
                )

    unknown = set(operations) - _OPERATIONS.keys()
    if unknown:
        raise ValueError(
            f"Unknown operation(s): {sorted(unknown)} -- "
            f"the only valid ones are: {sorted(_OPERATIONS)}"
        )

    groups: dict[str, list[dict]] = {}
    for row in data:
        groups.setdefault(_group_key(row, group_by), []).append(row)

    fields = _numeric_fields(data, group_by)

    result: dict[str, dict] = {}
    for key, rows in groups.items():
        values_per_field = {}
        for field in fields:
            # Found live: a field can be numeric in SOME rows and None in
            # others (e.g. "Dec" is missing in real financial data while the
            # year is still running) -- _numeric_fields still recognises it as
            # a numeric field. None values must be treated like missing
            # fields, otherwise sum/min/max crash.
            values = [r[field] for r in rows if field in r and r[field] is not None]
            if not values:
                continue
            computed = {op: _OPERATIONS[op](values) for op in operations}
            values_per_field[field] = computed if len(operations) > 1 else computed[operations[0]]
        result[key] = values_per_field

    if result and not any(v for v in result.values()):
        # Found live (real usage): group_by fitted (no KeyError), but NO row
        # had a numeric field for the chosen operations -- every group stayed
        # empty ({}), a technically successful but empty finding without any
        # error message. That is an error, not a success -- the fitting data
        # source was probably mixed up with one unsuitable for table.compute.
        available_fields = sorted({k for row in data for k in row})
        raise ValueError(
            f"No numeric values found for operations={operations!r} -- "
            f"fields present in the data: {available_fields}. Check group_by/operations "
            "or choose a more fitting data source."
        )

    return Result(data={"result": result}, summary=f"{len(result)} groups computed")


def _one_comparison(
    base: float, comparison: float, base_label: str | None = None, comparison_label: str | None = None,
) -> dict:
    difference = comparison - base
    percent_change = round(difference / base * 100, 2) if base != 0 else None
    ratio = round(comparison / base, 4) if base != 0 else None

    base_text = base_label or "base value"
    comparison_text = comparison_label or "comparison value"
    if difference == 0:
        summary = f"{comparison_text} ({comparison}) is equal to {base_text} ({base})"
    else:
        direction = "higher" if difference > 0 else "lower"
        summary = (
            f"{comparison_text} ({comparison}) is {abs(difference)} {direction} than "
            f"{base_text} ({base})"
        )
    if base == 0:
        summary += " (no percentage possible, as the base value is 0)"
    else:
        summary += f" ({percent_change:+.2f}%)"

    return {
        "base": base,
        "comparison": comparison,
        "difference": difference,
        "percent_change": percent_change,
        "ratio": ratio,
        "summary": summary,
    }


@tool(
    name="table.compare",
    description=(
        "Compares already determined numbers deterministically (difference, ratio, "
        "percentage change). Use it for EVERY comparison between two values -- two "
        "years, two categories, two files, actual vs. plan, whatever the concrete question "
        "asks for -- never work out a difference or percentage yourself and output it as text. "
        "First determine both values with table.compute (or another source), "
        "then pass them here. base_label/comparison_label briefly name what is compared "
        "(e.g. \"2023\" and \"2024\"), so the comparison stays traceable. For MORE THAN "
        "ONE pair of values (e.g. a comparison across several categories/seasons) ALWAYS use "
        "pairs with ALL pairs AT ONCE -- never call it several times one by one, let alone "
        "work out several differences in your head."
    ),
    schema={
        "type": "object",
        "properties": {
            "base": {"type": "number"},
            "comparison": {"type": "number"},
            "base_label": {"type": "string"},
            "comparison_label": {"type": "string"},
            "pairs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "base": {"type": "number"},
                        "comparison": {"type": "number"},
                        "base_label": {"type": "string"},
                        "comparison_label": {"type": "string"},
                    },
                    "required": ["base", "comparison"],
                },
            },
        },
        "required": [],
    },
    role="reader",
    writes=False,
    resource="none",
    duration_s=1,
    label="Compare values",
    history="Comparing values …",
)
def compare(
    ctx: Context,
    base: float | None = None,
    comparison: float | None = None,
    base_label: str | None = None,
    comparison_label: str | None = None,
    pairs: list[dict] | None = None,
) -> Result:
    single_given = base is not None or comparison is not None
    if single_given and pairs is not None:
        raise ValueError("Give only one of base/comparison or pairs, not both.")
    if not single_given and pairs is None:
        raise ValueError("Either base/comparison or pairs must be given.")

    if pairs is not None:
        results = [_one_comparison(**p) for p in pairs]
        return Result(
            data=results,
            summary="; ".join(r["summary"] for r in results),
        )

    result = _one_comparison(base, comparison, base_label, comparison_label)
    summary = result.pop("summary")
    return Result(data=result, summary=summary)


@tool(
    name="table.create_csv",
    description=(
        "Creates a new CSV file from a list of rows (objects -- the fields of the "
        "first row become the column names). Give either data OR source_step_ordinal, "
        "not both: data for rows you know yourself; source_step_ordinal (the "
        "ordinal of an earlier, already successful step of THIS job, see "
        "history) to take over its table data unchanged instead of copying it "
        "yourself -- useful for bigger tables, e.g. from a table.compute result. "
        "To update a CSV that was ITSELF created earlier with this tool (never an "
        "uploaded one!), also pass update_file_id -- the change is applied at once, "
        "the previous version is kept and can be restored with one click."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "data": {"type": "array", "items": {"type": "object"}},
            "source_step_ordinal": {"type": ["integer", "null"]},
            "update_file_id": {"type": "string"},
        },
        "required": ["title"],
    },
    role="editor",
    writes=True,
    resource="none",
    duration_s=2,
    label="Create CSV",
    history="Creating CSV …",
)
def create_csv(
    ctx: Context, title: str, data: list[dict] | None = None,
    source_step_ordinal: int | None = None, update_file_id: str | None = None,
) -> Result:
    if data is not None and source_step_ordinal is not None:
        raise ValueError("Give only one of data or source_step_ordinal, not both.")
    if data is None and source_step_ordinal is None:
        raise ValueError("Either data or source_step_ordinal must be given.")
    if source_step_ordinal is not None:
        # Deterministic reuse instead of delegating to a language model (as
        # in document.create_html/write/create_pdf): table data typically
        # comes from an earlier step (e.g. table.compute) -- a second
        # language model call phrased by the tool itself would "invent"
        # numbers instead of taking them over exactly.
        source = result_by_ordinal(ctx.previous_results, source_step_ordinal)
        if source is None:
            raise ValueError(ordinal_not_found_message(source_step_ordinal))
        data = tabular_data(source["data"])
        if data is None:
            raise ValueError(
                f"Step {source_step_ordinal} ({source['tool']}) has no tabular "
                "data -- source_step_ordinal doesn't fit here."
            )

    content = _csv_text(data).encode("utf-8")
    if update_file_id:
        file = ctx.storage.update(update_file_id, content=content, mime="text/csv")
        summary = f'CSV "{title}" updated'
    else:
        file = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".csv"),
            content=content,
            origin="generated",
            mime="text/csv",
        )
        summary = f'CSV "{title}" created'
    return Result(artifacts=[file], summary=summary)
