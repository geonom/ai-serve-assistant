"""Mermaid diagrams: the tool only stores the source text. Rendering happens client-side in the browser through the
vendored mermaid.js -- no Node/Puppeteer toolchain on the server."""
from assistant.tools.registry import Context, Result, tool


@tool(
    name="chart.mermaid",
    description=(
        "Creates a Mermaid diagram (flowchart, sequence diagram, Gantt, ...) "
        "from Mermaid source text."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "code": {"type": "string"},
        },
        "required": ["title", "code"],
    },
    role="editor",
    writes=True,
    label="Create Mermaid diagram",
    history="Creating Mermaid diagram …",
)
def mermaid(ctx: Context, title: str, code: str) -> Result:
    if not code.strip():
        raise ValueError("code must not be empty")
    stored = ctx.storage.new_file(
        ctx.project_id,
        path="",
        name=ctx.unique_name(title, ".mmd"),
        content=code.encode("utf-8"),
        origin="generated",
        mime="text/vnd.mermaid",
    )
    return Result(artifacts=[stored], summary=f'Mermaid diagram "{title}" created')
