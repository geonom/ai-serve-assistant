"""Chart tools: deterministic chart generation from structured data ("the assistant must be able to calculate
without calculating"). No LLM call in the tool itself, only matplotlib against the figures the plan provides."""
import io

import matplotlib

matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt  # noqa: E402

from assistant.tools.registry import Context, Result, tool  # noqa: E402

_NUMBER_SCHEMA = {"type": "array", "items": {"type": "number"}}
_SERIES_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "values": _NUMBER_SCHEMA},
        "required": ["name", "values"],
    },
}


_UPDATE_FILE_ID_SCHEMA = {"type": "string"}


def _save(ctx: Context, fig, title: str, update_file_id: str | None = None) -> Result:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    content = buffer.getvalue()
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=content, mime="image/png")
        summary = f'Chart "{title}" updated'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id, path="", name=ctx.unique_name(title, ".png"), content=content,
            origin="generated", mime="image/png",
        )
        summary = f'Chart "{title}" created'
    return Result(artifacts=[stored], summary=summary)


@tool(
    name="chart.bar",
    description=(
        "Creates a bar chart from categories and values. To update a chart created EARLIER "
        "BY YOU with this or another chart tool (never an uploaded picture!), "
        "additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}},
            "values": _NUMBER_SCHEMA,
            "y_axis": {"type": "string"},
            "update_file_id": _UPDATE_FILE_ID_SCHEMA,
        },
        "required": ["title", "categories", "values"],
    },
    role="editor",
    writes=True,
    label="Create bar chart",
    history="Creating bar chart …",
)
def bar(
    ctx: Context, title: str, categories: list[str], values: list[float], y_axis: str = "",
    update_file_id: str | None = None,
) -> Result:
    if len(categories) != len(values):
        raise ValueError("categories and values must have the same length")
    fig, ax = plt.subplots()
    ax.bar(categories, values)
    ax.set_title(title)
    if y_axis:
        ax.set_ylabel(y_axis)
    fig.autofmt_xdate(rotation=30)
    return _save(ctx, fig, title, update_file_id)


@tool(
    name="chart.pie",
    description=(
        "Creates a pie chart from categories and shares. To update a chart created EARLIER "
        "BY YOU with this or another chart tool (never an uploaded picture!), "
        "additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}},
            "values": _NUMBER_SCHEMA,
            "update_file_id": _UPDATE_FILE_ID_SCHEMA,
        },
        "required": ["title", "categories", "values"],
    },
    role="editor",
    writes=True,
    label="Create pie chart",
    history="Creating pie chart …",
)
def pie(
    ctx: Context, title: str, categories: list[str], values: list[float],
    update_file_id: str | None = None,
) -> Result:
    if len(categories) != len(values):
        raise ValueError("categories and values must have the same length")
    fig, ax = plt.subplots()
    ax.pie(values, labels=categories, autopct="%1.0f%%")
    ax.set_title(title)
    ax.axis("equal")
    return _save(ctx, fig, title, update_file_id)


@tool(
    name="chart.stacked",
    description=(
        "Creates a stacked bar chart from several series -- values are stacked ON TOP OF "
        "each other (part of the whole, e.g. civil + military make up the total budget). For a "
        "SIDE-BY-SIDE comparison between series (e.g. two years per category) use "
        "chart.grouped instead. To update a chart created EARLIER BY YOU with this or another "
        "chart tool (never an uploaded picture!), "
        "additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}},
            "series": _SERIES_SCHEMA,
            "y_axis": {"type": "string"},
            "update_file_id": _UPDATE_FILE_ID_SCHEMA,
        },
        "required": ["title", "categories", "series"],
    },
    role="editor",
    writes=True,
    label="Create stacked bar chart",
    history="Creating stacked bar chart …",
)
def stacked(
    ctx: Context, title: str, categories: list[str], series: list[dict], y_axis: str = "",
    update_file_id: str | None = None,
) -> Result:
    fig, ax = plt.subplots()
    bottom = [0.0] * len(categories)
    for one_series in series:
        values = one_series["values"]
        if len(values) != len(categories):
            raise ValueError(f"Series {one_series['name']!r}: values don't match categories")
        ax.bar(categories, values, bottom=bottom, label=one_series["name"])
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_title(title)
    if y_axis:
        ax.set_ylabel(y_axis)
    ax.legend()
    fig.autofmt_xdate(rotation=30)
    return _save(ctx, fig, title, update_file_id)


@tool(
    name="chart.grouped",
    description=(
        "Creates a grouped bar chart: several series SIDE BY SIDE per category "
        "(e.g. two years compared). Use it for a comparison between series -- NOT "
        "chart.stacked, which stacks values on top of each other (for part of the whole, not for a "
        "side-by-side comparison). To update a chart created EARLIER BY YOU with this or another "
        "chart tool (never an uploaded picture!), "
        "additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "categories": {"type": "array", "items": {"type": "string"}},
            "series": _SERIES_SCHEMA,
            "y_axis": {"type": "string"},
            "update_file_id": _UPDATE_FILE_ID_SCHEMA,
        },
        "required": ["title", "categories", "series"],
    },
    role="editor",
    writes=True,
    label="Create grouped bar chart",
    history="Creating grouped bar chart …",
)
def grouped(
    ctx: Context, title: str, categories: list[str], series: list[dict], y_axis: str = "",
    update_file_id: str | None = None,
) -> Result:
    fig, ax = plt.subplots()
    n = len(series)
    width = 0.8 / n
    x = list(range(len(categories)))
    for i, one_series in enumerate(series):
        values = one_series["values"]
        if len(values) != len(categories):
            raise ValueError(f"Series {one_series['name']!r}: values don't match categories")
        offset = [xi + (i - (n - 1) / 2) * width for xi in x]
        ax.bar(offset, values, width=width, label=one_series["name"])
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_title(title)
    if y_axis:
        ax.set_ylabel(y_axis)
    ax.legend()
    fig.autofmt_xdate(rotation=30)
    return _save(ctx, fig, title, update_file_id)


@tool(
    name="chart.line",
    description=(
        "Creates a line chart from one or more series over a shared "
        "x axis. To update a chart created EARLIER BY YOU with this or another chart tool "
        "(never an uploaded picture!), additionally "
        "give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "x_values": {"type": "array", "items": {"type": ["string", "number"]}},
            "series": _SERIES_SCHEMA,
            "y_axis": {"type": "string"},
            "update_file_id": _UPDATE_FILE_ID_SCHEMA,
        },
        "required": ["title", "x_values", "series"],
    },
    role="editor",
    writes=True,
    label="Create line chart",
    history="Creating line chart …",
)
def line(
    ctx: Context, title: str, x_values: list, series: list[dict], y_axis: str = "",
    update_file_id: str | None = None,
) -> Result:
    fig, ax = plt.subplots()
    for one_series in series:
        values = one_series["values"]
        if len(values) != len(x_values):
            raise ValueError(f"Series {one_series['name']!r}: values don't match x_values")
        ax.plot(x_values, values, marker="o", label=one_series["name"])
    ax.set_title(title)
    if y_axis:
        ax.set_ylabel(y_axis)
    if len(series) > 1:
        ax.legend()
    fig.autofmt_xdate(rotation=30)
    return _save(ctx, fig, title, update_file_id)
