import pytest

from assistant.tools import registry


def _empty_schema():
    return {"type": "object", "properties": {}}


def test_tool_decorator_registers_function():
    @registry.tool(name="test.register", description="A test tool", schema=_empty_schema())
    def my_tool(ctx):
        return registry.Result(summary="ok")

    definition = registry.get("test.register")
    assert definition.name == "test.register"
    assert definition.function is my_tool


def test_registered_function_stays_directly_callable():
    @registry.tool(name="test.callable", description="x", schema=_empty_schema())
    def my_tool(ctx):
        return registry.Result(summary="ran")

    assert my_tool(ctx=None).summary == "ran"


def test_decorator_sets_sensible_defaults():
    @registry.tool(name="test.defaults", description="x", schema=_empty_schema())
    def my_tool(ctx):
        ...

    d = registry.get("test.defaults")
    assert d.role == "reader"
    assert d.writes is False
    assert d.resource == "none"
    assert d.label
    assert d.history


def test_get_unknown_tool_raises_keyerror():
    with pytest.raises(KeyError):
        registry.get("does.not.exist")


def test_all_contains_registered_tools():
    @registry.tool(name="test.list_a", description="x", schema=_empty_schema())
    def a(ctx): ...

    @registry.tool(name="test.list_b", description="x", schema=_empty_schema())
    def b(ctx): ...

    names = {t.name for t in registry.all()}
    assert {"test.list_a", "test.list_b"} <= names


def test_check_contract_accepts_valid_definition():
    good = registry.ToolDefinition(
        name="test.good", description="Does something useful", schema=_empty_schema(),
        function=lambda ctx: None, role="reader", writes=False, label="Good", history="Running ...",
    )
    registry.check_contract(good)  # raises nothing


def test_check_contract_refuses_writing_reader_tool():
    bad = registry.ToolDefinition(
        name="test.bad", description="x", schema=_empty_schema(),
        function=lambda ctx: None, role="reader", writes=True, label="x", history="x",
    )
    with pytest.raises(AssertionError):
        registry.check_contract(bad)


def test_check_contract_refuses_name_without_namespace():
    bad = registry.ToolDefinition(
        name="withoutnamespace", description="x", schema=_empty_schema(),
        function=lambda ctx: None, label="x", history="x",
    )
    with pytest.raises(AssertionError):
        registry.check_contract(bad)


def test_check_contract_refuses_unknown_resource():
    bad = registry.ToolDefinition(
        name="test.resource", description="x", schema=_empty_schema(),
        function=lambda ctx: None, label="x", history="x", resource="gpu:invented",
    )
    with pytest.raises(AssertionError):
        registry.check_contract(bad)


def test_context_unique_name_appends_extension(ctx):
    name = ctx.unique_name("Revenue Q1", ".png")
    assert name.endswith(".png")
    assert "revenue" in name.lower() or "Revenue" in name


def test_context_unique_name_differs_for_same_base(ctx):
    a = ctx.unique_name("Title", ".png")
    b = ctx.unique_name("Title", ".png")
    assert a != b


def test_context_unique_name_falls_back_for_empty_base(ctx):
    name = ctx.unique_name("   ", ".png")
    assert name.endswith(".png")
    assert name != ".png"


@pytest.mark.parametrize("resource", ["gpu:stt", "gpu:tts"])
def test_check_contract_accepts_stt_and_tts_resources(resource):
    good = registry.ToolDefinition(
        name="test.audio", description="x", schema=_empty_schema(),
        function=lambda ctx: None, label="x", history="x", resource=resource,
        role="editor", writes=True,
    )
    registry.check_contract(good)  # raises nothing


def test_context_has_media_client(ctx):
    assert ctx.media is not None


def test_context_has_llm(ctx, fake_llm):
    assert ctx.llm is fake_llm


def test_context_has_goal_thread_context_and_previous_results_none_by_default(ctx):
    # The existing ctx fixture constructs Context without these fields --
    # proves backwards compatibility (the same pattern as llm above).
    assert ctx.goal is None
    assert ctx.thread_context is None
    assert ctx.previous_results is None


def test_result_by_ordinal_finds_match():
    previous_results = [
        {"ordinal": 1, "tool": "image.generate", "data": None},
        {"ordinal": 2, "tool": "table.compute", "data": [{"a": 1}]},
    ]

    match = registry.result_by_ordinal(previous_results, 2)

    assert match == {"ordinal": 2, "tool": "table.compute", "data": [{"a": 1}]}


def test_result_by_ordinal_returns_none_when_not_found():
    assert registry.result_by_ordinal([{"ordinal": 1, "tool": "x", "data": None}], 5) is None
    assert registry.result_by_ordinal(None, 5) is None


def test_tabular_data_list_stays_unchanged():
    assert registry.tabular_data([{"a": 1}]) == [{"a": 1}]


def test_tabular_data_unpacks_single_key_with_list():
    # Found live: document.ocr (structured) and knowledge.search wrap their
    # actual list of hits in a named key ("result"/"hits") instead of
    # returning it raw -- a plain isinstance(data, list) check (as originally
    # in table.create_csv) misses that and thereby refuses exactly the tools
    # for which source_step_ordinal would be needed most.
    assert registry.tabular_data({"result": [{"a": 1}]}) == [{"a": 1}]
    assert registry.tabular_data({"hits": [{"a": 1}]}) == [{"a": 1}]


def test_tabular_data_refuses_non_list_shaped():
    assert registry.tabular_data({"description": "A photo"}) is None
    assert registry.tabular_data({"a": [1], "b": [2]}) is None
    assert registry.tabular_data(None) is None
    assert registry.tabular_data("Text") is None


# Invariant: grows automatically with every newly registered tool as soon as
# assistant.tools (see __init__.py) registers it on import.
@pytest.mark.parametrize("definition", registry.all(), ids=lambda d: d.name)
def test_all_registered_tools_fulfil_contract(definition):
    registry.check_contract(definition)
