import pytest

from assistant.tools import registry

_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def test_decade_means_are_deterministic(ctx):
    data = [
        {"year": 1991, "civil": 10, "military": 4},
        {"year": 1995, "civil": 20, "military": 6},
        {"year": 2003, "civil": 30, "military": 12},
    ]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="decade", operations=["mean"]
    )

    assert result.data["result"]["1990s"]["civil"] == 15.0
    assert result.data["result"]["2000s"]["military"] == 12.0


def test_decade_also_reads_a_german_year_column(ctx):
    # A German table names its year column "jahr" -- the decade grouping
    # must keep handling it.
    data = [{"jahr": 1991, "wert": 10}, {"jahr": 1993, "wert": 5}]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="decade", operations=["sum"]
    )

    assert result.data["result"]["1990s"] == {"wert": 15}


def test_sum(ctx):
    data = [{"year": 1991, "value": 10}, {"year": 1993, "value": 5}]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="decade", operations=["sum"]
    )

    assert result.data["result"]["1990s"]["value"] == 15


def test_count(ctx):
    data = [{"year": 1991, "value": 10}, {"year": 1993, "value": 5}, {"year": 2001, "value": 1}]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="decade", operations=["count"]
    )

    assert result.data["result"]["1990s"]["value"] == 2
    assert result.data["result"]["2000s"]["value"] == 1


def test_min_and_max(ctx):
    data = [{"year": 1991, "value": 10}, {"year": 1993, "value": 5}]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="decade", operations=["min", "max"]
    )

    assert result.data["result"]["1990s"]["value"]["min"] == 5
    assert result.data["result"]["1990s"]["value"]["max"] == 10


def test_group_by_any_field(ctx):
    data = [
        {"category": "A", "value": 10},
        {"category": "A", "value": 20},
        {"category": "B", "value": 5},
    ]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="category", operations=["mean"]
    )

    assert result.data["result"]["A"]["value"] == 15.0
    assert result.data["result"]["B"]["value"] == 5.0


def test_unknown_operation_raises(ctx):
    with pytest.raises(ValueError):
        registry.get("table.compute").function(
            ctx, data=[{"year": 1991, "value": 1}], group_by="decade", operations=["nonsense"]
        )


def test_unknown_operation_names_the_valid_options(ctx):
    # Found live: without the valid names in the error message the model kept
    # guessing blindly (e.g. "Sum", "Average", "total") -- 8 failed attempts
    # for a single sum.
    with pytest.raises(ValueError) as exc_info:
        registry.get("table.compute").function(
            ctx, data=[{"year": 1991, "value": 1}], group_by="decade", operations=["Sum"]
        )
    for valid in ("mean", "sum", "count", "min", "max"):
        assert valid in str(exc_info.value)


def test_group_by_without_matching_field_raises_clear_error(ctx):
    # Found live: a model proposed a group_by that doesn't even exist as a
    # field in the data it supplied itself -- before there was only a bare
    # KeyError('research_duration'), without a hint what the actual problem is.
    with pytest.raises(ValueError, match="research_duration"):
        registry.get("table.compute").function(
            ctx, data=[{"value": 44, "description": "x"}], group_by="research_duration",
            operations=["sum"],
        )


def test_group_by_without_matching_field_with_mixed_field_names_raises_clear_error(ctx):
    # Found live: a real XLSX table with a title row before the actual header
    # row makes _read_xlsx collect several columns under the key None
    # (dict(zip(...)) with a repeated None key). sorted(row.keys()) in the
    # error message then crashed with a raw TypeError ('<' not supported
    # between NoneType and str) instead of an error message the model could
    # understand -- 19 failed attempts up to the safety limit, because the
    # model never got to see the real error.
    with pytest.raises(ValueError, match="month"):
        registry.get("table.compute").function(
            ctx, data=[{None: "Title", "income": 100}], group_by="month",
            operations=["sum"],
        )


def test_without_numeric_fields_raises_clear_error(ctx):
    # Found live (real usage): a model fed table.compute with search-hit-like
    # data without a real numeric field -- group_by fitted (no KeyError), but
    # every group stayed empty ({}), without any error message. A technically
    # successful but empty finding is an error, not a success.
    with pytest.raises(ValueError, match="description"):
        registry.get("table.compute").function(
            ctx, data=[{"category": "A", "description": "x"}], group_by="category",
            operations=["sum"],
        )


def test_with_at_least_one_non_empty_group_does_not_raise(ctx):
    # Counter-check: mixed data in which NOT every group stays empty is still
    # a legitimate, real success.
    data = [
        {"category": "A", "value": 5},
        {"category": "B", "description": "without a number"},
    ]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="category", operations=["sum"]
    )

    assert result.data["result"]["A"]["value"] == 5


def test_is_registered_as_read_only():
    d = registry.get("table.compute")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "none"


def test_computes_from_csv_file(ctx, storage, project):
    # Found live: an uploaded CSV table couldn't be used anywhere --
    # table.compute only knew data passed inline, never a file. CSV values
    # arrive as text and must become numbers, otherwise _numeric_fields
    # silently filters them out.
    csv_text = "year,value\n1991,10\n1993,5\n2001,1\n"
    file = storage.new_file(
        project.id, path="", name="values.csv", content=csv_text.encode("utf-8"),
        origin="upload", mime="text/csv",
    )

    result = registry.get("table.compute").function(
        ctx, file_id=file.id, group_by="decade", operations=["sum"]
    )

    assert result.data["result"]["1990s"]["value"] == 15
    assert result.data["result"]["2000s"]["value"] == 1


def test_computes_from_german_csv_file(ctx, storage, project):
    # German column names stay data -- the assistant must keep handling them.
    csv_text = "jahr,wert\n1991,10\n1993,5\n"
    file = storage.new_file(
        project.id, path="", name="werte.csv", content=csv_text.encode("utf-8"),
        origin="upload", mime="text/csv",
    )

    result = registry.get("table.compute").function(
        ctx, file_id=file.id, group_by="decade", operations=["sum"]
    )

    assert result.data["result"]["1990s"]["wert"] == 15


def _xlsx_bytes(rows: list[list]) -> bytes:
    import io

    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_computes_from_xlsx_file(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="values.xlsx",
        content=_xlsx_bytes([["category", "value"], ["A", 10], ["A", 20], ["B", 5]]),
        origin="upload", mime=_XLSX,
    )

    result = registry.get("table.compute").function(
        ctx, file_id=file.id, group_by="category", operations=["mean"]
    )

    assert result.data["result"]["A"]["value"] == 15.0
    assert result.data["result"]["B"]["value"] == 5.0


def test_computes_from_xlsx_with_title_row_before_the_header_row(ctx, storage, project):
    # Found live: a real table (dashboard sheet in a financial report) has a
    # title row BEFORE the actual header row. _read_xlsx used to take row 1 as
    # the header -- with a mostly empty title row dict(zip(...)) collected
    # several columns under the key None, which led to a barely interpretable
    # result (see also the None/str sorted() fix in _group_key). The header
    # row must be found instead: the first row in which most cells are filled
    # and text.
    file = storage.new_file(
        project.id, path="", name="with_title.xlsx",
        content=_xlsx_bytes([["Report 2024"], [], ["category", "value"], ["A", 10], ["A", 20], ["B", 5]]),
        origin="upload", mime=_XLSX,
    )

    result = registry.get("table.compute").function(
        ctx, file_id=file.id, group_by="category", operations=["mean"]
    )

    assert result.data["result"]["A"]["value"] == 15.0
    assert result.data["result"]["B"]["value"] == 5.0


def test_sheet_picks_a_non_active_sheet(ctx, storage, project):
    import io

    import openpyxl

    workbook = openpyxl.Workbook()
    active = workbook.active
    active.title = "Dashboard"
    active.append(["Unrelated title"])
    second = workbook.create_sheet("Income_2025")
    second.append(["category", "value"])
    second.append(["A", 10])
    second.append(["A", 20])
    second.append(["B", 5])
    buffer = io.BytesIO()
    workbook.save(buffer)
    file = storage.new_file(
        project.id, path="", name="several_sheets.xlsx", content=buffer.getvalue(), origin="upload",
        mime=_XLSX,
    )

    result = registry.get("table.compute").function(
        ctx, file_id=file.id, sheet="Income_2025", group_by="category", operations=["mean"]
    )

    assert result.data["result"]["A"]["value"] == 15.0
    assert result.data["result"]["B"]["value"] == 5.0


def test_unknown_sheet_names_the_available_sheets(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="values.xlsx", content=_xlsx_bytes([["category", "value"], ["A", 1]]),
        origin="upload", mime=_XLSX,
    )

    with pytest.raises(ValueError, match="'Sheet'"):
        registry.get("table.compute").function(
            ctx, file_id=file.id, sheet="DoesNotExist", group_by="category", operations=["sum"],
        )


def test_file_ids_combines_several_files_with_source_field(ctx, storage, project):
    a = storage.new_file(
        project.id, path="", name="jan_2025.csv", content=b"year,value\n2025,10\n",
        origin="upload", mime="text/csv",
    )
    b = storage.new_file(
        project.id, path="", name="jan_2026.csv", content=b"year,value\n2026,15\n",
        origin="upload", mime="text/csv",
    )

    result = registry.get("table.compute").function(
        ctx, file_ids=[a.id, b.id], group_by="_source", operations=["sum"]
    )

    assert result.data["result"]["jan_2025.csv"]["value"] == 10
    assert result.data["result"]["jan_2026.csv"]["value"] == 15


def test_file_ids_allows_mixed_csv_and_xlsx(ctx, storage, project):
    a = storage.new_file(
        project.id, path="", name="a.csv", content=b"year,value\n2025,10\n",
        origin="upload", mime="text/csv",
    )
    b = storage.new_file(
        project.id, path="", name="b.xlsx", content=_xlsx_bytes([["year", "value"], [2025, 20]]),
        origin="upload", mime=_XLSX,
    )

    result = registry.get("table.compute").function(
        ctx, file_ids=[a.id, b.id], group_by="year", operations=["sum"]
    )

    assert result.data["result"]["2025"]["value"] == 30


def test_file_id_and_file_ids_together_raises(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"year,value\n1991,1\n",
        origin="upload", mime="text/csv",
    )

    with pytest.raises(ValueError):
        registry.get("table.compute").function(
            ctx, file_id=file.id, file_ids=[file.id], group_by="decade", operations=["sum"],
        )


def test_numeric_field_with_partly_empty_values_is_not_counted(ctx):
    # Found live: real financial data often has a field that is only filled
    # in SOME rows (e.g. "dec" is missing because the year isn't over yet) --
    # _numeric_fields still recognises the field as numeric (it IS int/float
    # in other rows), but the aggregation used to take every value unchecked,
    # None included -- sum()/min()/max() then crashed with a TypeError
    # instead of simply skipping the missing values.
    data = [
        {"category": "A", "value": 10, "dec": 5},
        {"category": "A", "value": 20, "dec": None},
    ]

    result = registry.get("table.compute").function(
        ctx, data=data, group_by="category", operations=["sum"]
    )

    assert result.data["result"]["A"]["dec"] == 5


def test_data_and_file_id_together_raises(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="x.csv", content=b"year,value\n1991,1\n",
        origin="upload", mime="text/csv",
    )

    with pytest.raises(ValueError):
        registry.get("table.compute").function(
            ctx, data=[{"year": 1991, "value": 1}], file_id=file.id,
            group_by="decade", operations=["sum"],
        )


def test_neither_data_nor_file_id_raises(ctx):
    with pytest.raises(ValueError):
        registry.get("table.compute").function(
            ctx, group_by="decade", operations=["sum"],
        )


def test_compute_with_source_step_ordinal_takes_data_over_unchanged(ctx):
    # Found live: without this option a model had to copy numbers from an
    # earlier step (above all document.ocr) out of the history text, which is
    # shortened for readability, instead of taking them over
    # deterministically. Reproducibly wrong: a correctly read 68 became 55
    # while copying. source_step_ordinal closes exactly this gap, as in
    # table.create_csv.
    import dataclasses

    source_data = {"result": [
        {"industry": "Administration", "rate": 35}, {"industry": "IT & Software", "rate": 68},
    ]}
    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[{"ordinal": 1, "tool": "document.ocr", "data": source_data}],
    )

    result = registry.get("table.compute").function(
        ctx_with_source, source_step_ordinal=1, group_by="industry", operations=["sum"],
    )

    assert result.data["result"]["IT & Software"]["rate"] == 68
    assert result.data["result"]["Administration"]["rate"] == 35


def test_compute_with_source_step_ordinal_unwraps_a_hits_key(ctx):
    # knowledge.search wraps its hit list in a key of its own instead of
    # "result" -- both forms (any tool returning ONE key with a list) must
    # work as a source, not only document.ocr's.
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[{
            "ordinal": 0, "tool": "knowledge.search",
            "data": {"hits": [{"industry": "Education", "rate": 22}]},
        }],
    )

    result = registry.get("table.compute").function(
        ctx_with_source, source_step_ordinal=0, group_by="industry", operations=["sum"],
    )

    assert result.data["result"]["Education"]["rate"] == 22


def test_compute_raises_when_ordinal_not_found(ctx):
    with pytest.raises(ValueError, match="ordinal=3") as exc_info:
        registry.get("table.compute").function(
            ctx, source_step_ordinal=3, group_by="industry", operations=["sum"],
        )
    # Found live: ordinals count anew per job -- the message must say so
    # explicitly, otherwise a model keeps trying to reference an earlier job
    # through it.
    text = str(exc_info.value).lower()
    assert "per job" in text
    assert "earlier" in text


def test_compute_raises_when_source_is_not_tabular(ctx):
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 1, "tool": "image.analyze", "data": {"description": "A photo"}},
        ],
    )

    with pytest.raises(ValueError, match="image.analyze"):
        registry.get("table.compute").function(
            ctx_with_source, source_step_ordinal=1, group_by="industry", operations=["sum"],
        )


def test_compute_with_data_and_source_step_ordinal_together_raises(ctx):
    with pytest.raises(ValueError):
        registry.get("table.compute").function(
            ctx, data=[{"a": 1}], source_step_ordinal=1,
            group_by="decade", operations=["sum"],
        )


def test_compare_computes_difference_percentage_and_ratio(ctx):
    result = registry.get("table.compare").function(
        ctx, base=72500, comparison=81000, base_label="2023", comparison_label="2024",
    )

    assert result.data["difference"] == 8500
    assert result.data["percent_change"] == 11.72
    assert result.data["ratio"] == round(81000 / 72500, 4)
    assert "2023" in result.summary
    assert "2024" in result.summary


def test_compare_negative_difference(ctx):
    result = registry.get("table.compare").function(ctx, base=100, comparison=80)

    assert result.data["difference"] == -20
    assert result.data["percent_change"] == -20.0
    assert "lower" in result.summary


def test_compare_base_zero_gives_no_percentage_without_crashing(ctx):
    # Motivated live: the base can be 0 (e.g. a new category without a value
    # for the previous year) -- a percentage would be mathematically
    # undefined but must not crash.
    result = registry.get("table.compare").function(ctx, base=0, comparison=50)

    assert result.data["difference"] == 50
    assert result.data["percent_change"] is None
    assert result.data["ratio"] is None


def test_compare_equal_values(ctx):
    result = registry.get("table.compare").function(ctx, base=50, comparison=50)

    assert result.data["difference"] == 0
    assert result.data["percent_change"] == 0.0
    assert "equal" in result.summary


def test_compare_is_registered_as_read_only():
    d = registry.get("table.compare")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "none"


def test_compare_with_pairs_computes_all_and_returns_a_list(ctx):
    # Found live: the model called table.compare only ONCE and worked out the
    # remaining differences in its head -- two of four wrong. pairs makes the
    # repeated computing structurally unnecessary: all value pairs in a
    # single, guaranteed correct call.
    result = registry.get("table.compare").function(
        ctx,
        pairs=[
            {"base": 2.5, "comparison": 3.8, "base_label": "Winter 1925", "comparison_label": "Winter 2025"},
            {"base": 16.4, "comparison": 18.6, "base_label": "Summer 1925", "comparison_label": "Summer 2025"},
        ],
    )

    assert len(result.data) == 2
    assert result.data[0]["difference"] == pytest.approx(1.3)
    assert result.data[1]["difference"] == pytest.approx(2.2)
    assert "Winter" in result.summary
    assert "Summer" in result.summary


def test_compare_with_single_pair_behaves_as_before(ctx):
    # Regression guard: Result.data stays a single dict for the single-pair
    # case, no switch to a list for existing callers.
    result = registry.get("table.compare").function(ctx, base=100, comparison=120)

    assert isinstance(result.data, dict)
    assert result.data["difference"] == 20


def test_compare_raises_when_base_and_pairs_given(ctx):
    with pytest.raises(ValueError):
        registry.get("table.compare").function(
            ctx, base=1, comparison=2, pairs=[{"base": 1, "comparison": 2}],
        )


def test_compare_raises_when_neither_single_pair_nor_pairs_given(ctx):
    with pytest.raises(ValueError):
        registry.get("table.compare").function(ctx)


def test_create_csv_saves_a_new_file(ctx, storage):
    result = registry.get("table.create_csv").function(
        ctx, title="Annual report", data=[{"year": 2024, "value": 10}, {"year": 2025, "value": 20}],
    )

    assert len(result.artifacts) == 1
    file = result.artifacts[0]
    assert file.mime == "text/csv"
    assert file.name.endswith(".csv")
    text = storage.read_content(file.id).decode("utf-8")
    assert "year" in text and "value" in text
    assert "2024" in text and "10" in text
    assert "2025" in text and "20" in text


def test_create_csv_with_different_fields_per_row(ctx, storage):
    # Found live: the model supplied a row with an extra field missing in
    # other rows (e.g. only the last row of a series gets a computed column).
    # csv.DictWriter used to take only the fields of the FIRST row as column
    # names -- every differing row crashed the whole call with "dict contains
    # fields not in fieldnames".
    result = registry.get("table.create_csv").function(
        ctx, title="Uneven fields",
        data=[
            {"year": 2023, "amount": 72500},
            {"year": 2024, "amount": 81000, "growth_percent": 11.72},
        ],
    )

    text = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "year,amount,growth_percent" in text
    assert "2023,72500," in text  # a missing field becomes empty, not left out
    assert "2024,81000,11.72" in text


def test_create_csv_is_registered_and_writes():
    d = registry.get("table.create_csv")
    assert d.role == "editor"
    assert d.writes is True


def test_create_csv_without_update_file_id_creates_version_1(ctx, storage):
    result = registry.get("table.create_csv").function(
        ctx, title="New", data=[{"year": 2024, "value": 1}],
    )

    assert result.artifacts[0].current_version == 1


def test_create_csv_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("table.create_csv").function(
        ctx, title="Report", data=[{"year": 2024, "value": 1}],
    )

    second = registry.get("table.create_csv").function(
        ctx, title="Report", data=[{"year": 2024, "value": 2}],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
    text = storage.read_content(second.artifacts[0].id).decode("utf-8")
    assert "2" in text


def test_create_csv_with_source_step_ordinal_takes_data_over_unchanged(ctx, storage):
    import dataclasses

    source_data = [{"year": 2024, "value": 10}, {"year": 2025, "value": 20}]
    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[{"ordinal": 3, "tool": "table.compute", "data": source_data}],
    )

    result = registry.get("table.create_csv").function(
        ctx_with_source, title="Export", source_step_ordinal=3,
    )

    text = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "2024,10" in text
    assert "2025,20" in text


def test_create_csv_raises_when_ordinal_not_found(ctx):
    import dataclasses

    ctx_without_source = dataclasses.replace(ctx, previous_results=[])

    with pytest.raises(ValueError, match="ordinal=3") as exc_info:
        registry.get("table.create_csv").function(
            ctx_without_source, title="Export", source_step_ordinal=3,
        )
    text = str(exc_info.value).lower()
    assert "per job" in text
    assert "earlier" in text


def test_create_csv_with_source_step_ordinal_unwraps_dict_with_one_list(ctx, storage):
    # document.ocr/knowledge.search deliver their rows under a named key
    # ("result"/the hit list), not as a bare list -- the same gap as with
    # table.compute, closed through the shared unwrapper tabular_data()
    # instead of only isinstance(..., list).
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[{
            "ordinal": 2, "tool": "document.ocr",
            "data": {"result": [{"industry": "IT & Software", "rate": 68}]},
        }],
    )

    result = registry.get("table.create_csv").function(
        ctx_with_source, title="Export", source_step_ordinal=2,
    )

    text = storage.read_content(result.artifacts[0].id).decode("utf-8")
    assert "IT & Software,68" in text


def test_create_csv_raises_when_source_is_not_tabular(ctx):
    import dataclasses

    ctx_with_source = dataclasses.replace(
        ctx,
        previous_results=[
            {"ordinal": 1, "tool": "image.analyze", "data": {"description": "A photo"}},
        ],
    )

    with pytest.raises(ValueError, match="image.analyze"):
        registry.get("table.create_csv").function(
            ctx_with_source, title="Export", source_step_ordinal=1,
        )


def test_create_csv_raises_when_neither_data_nor_ordinal_given(ctx):
    with pytest.raises(ValueError):
        registry.get("table.create_csv").function(ctx, title="Export")


def test_create_csv_raises_when_both_given(ctx):
    with pytest.raises(ValueError):
        registry.get("table.create_csv").function(
            ctx, title="Export", data=[{"a": 1}], source_step_ordinal=1,
        )
