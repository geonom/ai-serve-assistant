import pytest

from assistant.tools import registry

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_bar_creates_png_artifact(ctx, storage):
    result = registry.get("chart.bar").function(
        ctx, title="Revenue", categories=["Jan", "Feb", "Mar"], values=[10, 20, 15],
    )

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


def test_bar_refuses_unequal_lengths(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.bar").function(
            ctx, title="Broken", categories=["A", "B"], values=[1],
        )


def test_pie_creates_png_artifact(ctx, storage):
    result = registry.get("chart.pie").function(
        ctx, title="Market shares", categories=["A", "B", "C"], values=[50, 30, 20],
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


def test_pie_refuses_unequal_lengths(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.pie").function(
            ctx, title="Broken", categories=["A", "B", "C"], values=[1, 2],
        )


def test_stacked_creates_png_artifact(ctx, storage):
    result = registry.get("chart.stacked").function(
        ctx,
        title="Spending",
        categories=["2024", "2025"],
        series=[
            {"name": "Civil", "values": [10, 20]},
            {"name": "Military", "values": [4, 6]},
        ],
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


def test_stacked_refuses_unequal_series_length(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.stacked").function(
            ctx,
            title="Broken",
            categories=["2024", "2025"],
            series=[{"name": "X", "values": [1]}],
        )


def test_grouped_creates_chart_with_several_series(ctx, storage):
    # Found live: for a comparison of years (1925 vs. 2025 side by side per
    # season) there was no fitting tool -- chart.stacked STACKS values on top
    # of each other, semantically wrong for a side-by-side comparison. The
    # model needed 4 failed attempts before it (wrongly) made do with stacked.
    result = registry.get("chart.grouped").function(
        ctx,
        title="Temperature comparison",
        categories=["Winter", "Summer"],
        series=[
            {"name": "1925", "values": [2.5, 16.4]},
            {"name": "2025", "values": [3.8, 18.6]},
        ],
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


def test_grouped_refuses_unequal_series_length(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.grouped").function(
            ctx, title="Broken", categories=["2024", "2025"], series=[{"name": "X", "values": [1]}],
        )


def test_grouped_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("chart.grouped").function(
        ctx, title="Comparison", categories=["2024"], series=[{"name": "Civil", "values": [10]}],
    )

    second = registry.get("chart.grouped").function(
        ctx, title="Comparison", categories=["2024"], series=[{"name": "Civil", "values": [12]}],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


def test_grouped_is_registered_and_writing():
    d = registry.get("chart.grouped")
    assert d.role == "editor"
    assert d.writes is True


def test_line_creates_png_artifact(ctx, storage):
    result = registry.get("chart.line").function(
        ctx,
        title="Trend",
        x_values=["Mon", "Tue", "Wed"],
        series=[{"name": "Temperature", "values": [12.0, 14.5, 13.0]}],
    )

    stored = result.artifacts[0]
    assert stored.mime == "image/png"
    assert storage.read_content(stored.id).startswith(PNG_MAGIC)


def test_line_refuses_unequal_series_length(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.line").function(
            ctx, title="Broken", x_values=["Mon", "Tue", "Wed"],
            series=[{"name": "X", "values": [1, 2]}],
        )


@pytest.mark.parametrize("name", [
    "chart.bar", "chart.pie", "chart.stacked", "chart.line",
])
def test_chart_tools_are_registered_and_writing(name):
    d = registry.get(name)
    assert d.role == "editor"
    assert d.writes is True


def test_two_charts_with_same_title_dont_collide(ctx, storage):
    a = registry.get("chart.bar").function(
        ctx, title="Revenue", categories=["Jan"], values=[1],
    )
    b = registry.get("chart.bar").function(
        ctx, title="Revenue", categories=["Feb"], values=[2],
    )

    assert a.artifacts[0].id != b.artifacts[0].id


def test_bar_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("chart.bar").function(
        ctx, title="Revenue", categories=["Jan"], values=[1],
    )

    second = registry.get("chart.bar").function(
        ctx, title="Revenue", categories=["Jan", "Feb"], values=[1, 2],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


def test_pie_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("chart.pie").function(
        ctx, title="Market shares", categories=["A", "B"], values=[50, 50],
    )

    second = registry.get("chart.pie").function(
        ctx, title="Market shares", categories=["A", "B"], values=[70, 30],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


def test_stacked_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("chart.stacked").function(
        ctx, title="Spending", categories=["2024"], series=[{"name": "Civil", "values": [10]}],
    )

    second = registry.get("chart.stacked").function(
        ctx, title="Spending", categories=["2024"], series=[{"name": "Civil", "values": [12]}],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2


def test_line_with_update_file_id_raises_version(ctx, storage):
    first = registry.get("chart.line").function(
        ctx, title="Trend", x_values=["Mon"], series=[{"name": "Temperature", "values": [12.0]}],
    )

    second = registry.get("chart.line").function(
        ctx, title="Trend", x_values=["Mon", "Tue"],
        series=[{"name": "Temperature", "values": [12.0, 14.0]}],
        update_file_id=first.artifacts[0].id,
    )

    assert second.artifacts[0].id == first.artifacts[0].id
    assert second.artifacts[0].current_version == 2
