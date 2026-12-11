import pytest

from assistant.tools import registry


def test_mermaid_stores_source_as_artifact(ctx, storage):
    code = "flowchart TD\n  A[Start] --> B[End]"

    result = registry.get("chart.mermaid").function(ctx, title="Flow", code=code)

    assert len(result.artifacts) == 1
    stored = result.artifacts[0]
    assert stored.mime == "text/vnd.mermaid"
    assert stored.name.endswith(".mmd")
    assert storage.read_content(stored.id) == code.encode("utf-8")


def test_mermaid_refuses_empty_code(ctx):
    with pytest.raises(ValueError):
        registry.get("chart.mermaid").function(ctx, title="Empty", code="   ")


def test_mermaid_is_registered_and_writing():
    d = registry.get("chart.mermaid")
    assert d.role == "editor"
    assert d.writes is True


def test_two_mermaid_diagrams_with_same_title_dont_collide(ctx):
    a = registry.get("chart.mermaid").function(ctx, title="Flow", code="flowchart TD\nA-->B")
    b = registry.get("chart.mermaid").function(ctx, title="Flow", code="flowchart TD\nC-->D")

    assert a.artifacts[0].id != b.artifacts[0].id
