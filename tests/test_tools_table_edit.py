"""table.edit and table.export (assistant/tools/table_edit.py): tables are changed by exact operations -- never by a
language model retyping them --, uploaded files are never overwritten, the assistant's own tables get a new version
(the old one restorable), and tables can be saved as Excel or CSV."""
import io

import openpyxl
import pytest

from assistant.tools import registry

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CSV = b"name,city,score\nAnna,Kiel,3\nBen,Bonn,5\nCara,Kiel,4\n"


def edit(ctx, **kw):
    return registry.get("table.edit").function(ctx, **kw)


def export(ctx, **kw):
    return registry.get("table.export").function(ctx, **kw)


def rows_of(storage, file_id):
    f = storage.get_file(file_id)
    content = storage.read_content(file_id)
    if f.mime == XLSX:
        ws = openpyxl.load_workbook(io.BytesIO(content)).active
        values = list(ws.iter_rows(values_only=True))
        return [dict(zip(values[0], r)) for r in values[1:]]
    import csv
    return list(csv.DictReader(io.StringIO(content.decode("utf-8"))))


@pytest.fixture
def uploaded(storage, project):
    return storage.new_file(project.id, path="", name="people.csv", content=CSV, origin="upload", mime="text/csv")


def test_operations_in_order_on_a_copy_of_an_upload(ctx, storage, uploaded):
    result = edit(ctx, file_id=uploaded.id, title="People sorted", operations=[
        {"op": "set", "row": 0, "column": "score", "value": 7},
        {"op": "add_row", "values": {"name": "Dora", "city": "Ulm", "score": 1}},
        {"op": "add_column", "name": "team", "value": "red"},
        {"op": "rename_column", "from": "city", "to": "town"},
        {"op": "sort", "by": "score", "descending": True},
    ])
    new = result.artifacts[0]
    assert new.id != uploaded.id and new.mime == "text/csv"
    assert storage.read_content(uploaded.id) == CSV                  # the upload is untouched
    rows = rows_of(storage, new.id)
    assert [r["name"] for r in rows] == ["Anna", "Ben", "Cara", "Dora"]
    assert rows[0]["score"] == "7" and rows[0]["town"] == "Kiel" and rows[0]["team"] == "red"
    assert result.data["rows"] == 4 and result.data["columns"] == ["name", "town", "score", "team"]


def test_filter_delete_and_columns(ctx, storage, uploaded):
    result = edit(ctx, file_id=uploaded.id, title="Kiel", operations=[
        {"op": "filter", "where": {"city": "Kiel"}},
        {"op": "delete_column", "name": "city"},
    ])
    assert rows_of(storage, result.artifacts[0].id) == [{"name": "Anna", "score": "3"}, {"name": "Cara", "score": "4"}]
    result = edit(ctx, file_id=uploaded.id, title="No Ben", operations=[{"op": "delete_rows", "where": {"name": "Ben"}}])
    assert [r["name"] for r in rows_of(storage, result.artifacts[0].id)] == ["Anna", "Cara"]
    result = edit(ctx, file_id=uploaded.id, title="First", operations=[{"op": "delete_rows", "rows": [1, 2]}])
    assert [r["name"] for r in rows_of(storage, result.artifacts[0].id)] == ["Anna"]


def test_its_own_table_gets_a_new_version(ctx, storage):
    made = registry.get("table.create_csv").function(ctx, title="Scores", data=[{"name": "Anna", "score": 3}])
    own = made.artifacts[0]
    result = edit(ctx, file_id=own.id, update_file_id=own.id, title="Scores",
                  operations=[{"op": "set", "row": 0, "column": "score", "value": 9}])
    assert result.artifacts[0].id == own.id
    assert storage.get_file(own.id).current_version == 2
    assert rows_of(storage, own.id)[0]["score"] == "9"


def test_an_upload_is_never_updated_in_place(ctx, uploaded):
    with pytest.raises(ValueError, match="uploaded"):
        edit(ctx, file_id=uploaded.id, update_file_id=uploaded.id, title="x",
             operations=[{"op": "set", "row": 0, "column": "score", "value": 1}])


def test_excel_in_and_out(ctx, storage, project):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Budget"
    ws.append(["item", "amount"])
    ws.append(["rent", 900])
    ws.append(["food", 300])
    buf = io.BytesIO()
    wb.save(buf)
    up = storage.new_file(project.id, path="", name="budget.xlsx", content=buf.getvalue(), origin="upload", mime=XLSX)
    result = edit(ctx, file_id=up.id, title="Budget plus", operations=[
        {"op": "add_row", "values": {"item": "travel", "amount": 150}}])
    new = result.artifacts[0]
    assert new.mime == XLSX and new.name.endswith(".xlsx")
    assert rows_of(storage, new.id) == [{"item": "rent", "amount": 900}, {"item": "food", "amount": 300},
                                         {"item": "travel", "amount": 150}]
    assert openpyxl.load_workbook(io.BytesIO(storage.read_content(new.id))).active.title == "Budget"


def test_bad_operations_say_what_is_wrong(ctx, uploaded):
    cases = [
        ([{"op": "explode"}], "unknown operation"),
        ([{"op": "set", "row": 10, "column": "score", "value": 1}], "row 10"),
        ([{"op": "set", "row": 0, "column": "nope", "value": 1}], "no column"),
        ([{"op": "rename_column", "from": "city", "to": "name"}], "exists"),
        ([{"op": "sort", "by": "nope"}], "no column"),
        ([], "at least one"),
        ([{"op": "filter", "where": {}}], "where"),
    ]
    for ops, message in cases:
        with pytest.raises(ValueError, match=message):
            edit(ctx, file_id=uploaded.id, title="x", operations=ops)


def test_sorting_numbers_as_numbers(ctx, storage, project):
    up = storage.new_file(project.id, path="", name="n.csv", content=b"v\n10\n9\n100\n", origin="upload",
                          mime="text/csv")
    result = edit(ctx, file_id=up.id, title="sorted", operations=[{"op": "sort", "by": "v"}])
    assert [r["v"] for r in rows_of(storage, result.artifacts[0].id)] == ["9", "10", "100"]


def test_export_a_file_or_step_data_as_excel_or_csv(ctx, storage, uploaded):
    result = export(ctx, file_id=uploaded.id, title="People", format="xlsx")
    f = result.artifacts[0]
    assert f.mime == XLSX and f.name.endswith(".xlsx")
    assert rows_of(storage, f.id)[1] == {"name": "Ben", "city": "Bonn", "score": 5}   # numbers stay numbers
    ctx.previous_results = [{"ordinal": 2, "tool": "table.compute", "data": {"result": [{"decade": "1990s", "mean": 15.0}]}}]
    result = export(ctx, source_step_ordinal=2, title="Means", format="csv")
    assert rows_of(storage, result.artifacts[0].id) == [{"decade": "1990s", "mean": "15.0"}]
    with pytest.raises(ValueError):
        export(ctx, title="x", format="xlsx")
    with pytest.raises(ValueError):
        export(ctx, file_id=uploaded.id, title="x", format="pdf")


def test_both_tools_meet_the_registry_contract():
    for name in ("table.edit", "table.export"):
        registry.check_contract(registry.get(name))
