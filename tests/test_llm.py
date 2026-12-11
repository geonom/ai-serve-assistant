import json

from assistant.llm import FakeLLM, Intent, _history_text, base_system_text
from assistant.tools.registry import ToolDefinition


def _tool(name: str, description: str) -> ToolDefinition:
    return ToolDefinition(name=name, description=description, schema={}, function=lambda **_: None)


async def test_fakellm_streams_the_default_reply_word_by_word():
    llm = FakeLLM()

    deltas = [d async for d in llm.reply([{"role": "user", "content": "Hello"}])]

    assert len(deltas) > 1  # really streamed, not a single block
    assert "".join(deltas).strip() == "(FakeLLM reply)"


async def test_fakellm_returns_the_configured_reply_per_last_question():
    llm = FakeLLM(replies={"What's your name?": "Assistant"})

    deltas = [d async for d in llm.reply([{"role": "user", "content": "What's your name?"}])]

    assert "".join(deltas).strip() == "Assistant"


def test_base_system_text_contains_the_assistant_identity():
    text = base_system_text([])

    assert "ai-serve" in text


def test_base_system_text_rules_out_foreign_ai_identities_explicitly():
    # Found live: without any system message the model slipped into a
    # ChatGPT/DALL-E identity in the chat path (reply()) and claimed wrong
    # abilities (e.g. "can't edit files", although image.edit exists) -- an
    # explicit statement is needed.
    text = base_system_text([])

    assert "ChatGPT" in text
    assert "DALL-E" in text


def test_base_system_text_forbids_tool_call_syntax():
    # Found live: as soon as the tool catalogue showed up in the system prompt,
    # the model tried to produce tool call syntax despite the plain chat path
    # (no response_format, no tools in the payload) and leaked raw
    # "<|tool_call|>call:image.list_loras{}<|tool_call|>" as visible text --
    # must be forbidden explicitly.
    text = base_system_text([_tool("image.list_loras", "x")])

    assert "tool_call" in text.lower() or "tool call" in text.lower()


def test_base_system_text_contains_the_tool_catalogue():
    tools = [_tool("image.generate", "Generates a picture from a description.")]

    text = base_system_text(tools)

    assert "image.generate" in text
    assert "Generates a picture from a description." in text


def test_base_system_text_without_tools_does_not_crash():
    text = base_system_text([])

    assert "ai-serve" in text


def test_base_system_text_appends_system_prompt_extra():
    text = base_system_text([], system_prompt_extra="Always answer in German.")

    assert "Always answer in German." in text


def test_base_system_text_works_without_system_prompt_extra():
    text = base_system_text([])

    assert "ai-serve" in text


def test_history_text_shows_the_real_ordinal_not_the_list_position():
    # Found live (own eval run): the display used to number by list position
    # (1., 2., 3., ...), but source_step_ordinal(s) compares against the REAL,
    # 0-based step ordinal from the database -- a model that took "step 2"
    # from the display actually referred to ordinal 1 (0-based), not ordinal 2.
    # Reproduced three times (once live, twice in the eval run). The display
    # must show exactly the real ordinal, so "what I see" and "what I must
    # refer to" match.
    history = [
        {"ordinal": 0, "tool": "document.ocr", "arguments": {}, "result": "ok"},
        {"ordinal": 1, "tool": "document.ocr", "arguments": {}, "result": "ok"},
        {"ordinal": 2, "tool": "table.compare", "arguments": {}, "result": "ok"},
    ]

    text = _history_text(history)

    assert "2. document.ocr" not in text  # former behaviour (list position 2 = 1-based)
    assert "0. document.ocr" in text
    assert "1. document.ocr" in text
    assert "2. table.compare" in text


def test_history_text_without_ordinal_falls_back_to_list_position():
    # Backwards compatibility: history entries without "ordinal" (e.g. in
    # existing tests/scripts) must not crash.
    history = [{"tool": "x", "arguments": {}, "result": "ok"}]

    text = _history_text(history)

    assert "x" in text


def test_history_text_without_steps_shows_placeholder():
    assert _history_text([]) == "(no steps yet)"


async def test_fakellm_reply_records_tools():
    llm = FakeLLM()
    tools = [_tool("image.generate", "x")]

    async for _ in llm.reply([{"role": "user", "content": "Hi"}], tools=tools):
        pass

    assert llm.tool_calls == [tools]


async def test_fakellm_reply_tools_empty_by_default():
    llm = FakeLLM()

    async for _ in llm.reply([{"role": "user", "content": "Hi"}]):
        pass

    assert llm.tool_calls == [[]]


async def test_fakellm_records_calls_with_the_full_history():
    llm = FakeLLM()
    history = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]

    async for _ in llm.reply(history):
        pass

    assert llm.calls == [history]


async def test_fakellm_next_step_returns_conversation_by_default():
    llm = FakeLLM()

    intent = await llm.next_step("How are you?", tools=[], history=[])

    assert intent.kind == "conversation"


async def test_fakellm_next_step_returns_the_script_in_order():
    goal = "Analyse the pictures and edit the fitting one"
    script = [
        Intent(kind="tool", tool="image.analyze", arguments={"file_id": "a"}),
        Intent(kind="tool", tool="image.analyze", arguments={"file_id": "b"}),
        Intent(kind="tool", tool="image.edit", arguments={"file_id": "b", "prompt": "x"}),
        Intent(kind="done", summary="Edited picture b"),
    ]
    llm = FakeLLM(intents={goal: script})

    results = []
    history = []
    for _ in range(4):
        intent = await llm.next_step(goal, tools=[], history=history)
        results.append(intent)
        history.append({"tool": intent.tool, "arguments": intent.arguments, "result": "ok"})

    assert results == script


async def test_fakellm_next_step_accepts_a_callable_script():
    # For chains where a later step needs an argument from an earlier step's
    # result (e.g. a file_id that only comes into being at run time), a fixed
    # list isn't enough -- a callable gets the history so far and can decide
    # itself.
    goal = "Make something and use it further"

    def script(history):
        if not history:
            return Intent(kind="tool", tool="make", arguments={})
        return Intent(kind="done", summary=f"used {history[0]['result']}")

    llm = FakeLLM(intents={goal: script})

    first = await llm.next_step(goal, tools=[], history=[])
    second = await llm.next_step(
        goal, tools=[], history=[{"tool": "make", "arguments": {}, "result": "id-123"}]
    )

    assert first.tool == "make"
    assert second.kind == "done"
    assert second.summary == "used id-123"


async def test_fakellm_next_step_returns_done_when_the_script_is_exhausted():
    goal = "One step"
    llm = FakeLLM(intents={goal: [Intent(kind="tool", tool="x", arguments={})]})

    await llm.next_step(goal, tools=[], history=[])
    intent = await llm.next_step(goal, tools=[], history=[{"tool": "x"}])

    assert intent.kind == "done"


async def test_intent_required_tools_default_none():
    intent = Intent(kind="tool", tool="x", arguments={})

    assert intent.required_tools is None


async def test_fakellm_next_step_returns_required_tools_from_the_script():
    goal = "Make something in several steps"
    script = [
        Intent(
            kind="tool", tool="a", arguments={},
            required_tools=["a", "b"],
        ),
    ]
    llm = FakeLLM(intents={goal: script})

    intent = await llm.next_step(goal, tools=[], history=[])

    assert intent.required_tools == ["a", "b"]


async def test_intent_required_counts_default_none():
    intent = Intent(kind="tool", tool="x", arguments={})

    assert intent.required_counts is None


async def test_intent_category_default_none():
    intent = Intent(kind="tool", tool="x", arguments={})

    assert intent.category is None


async def test_fakellm_next_step_returns_category_from_the_script():
    goal = "Generate pictures per kind of tree"
    script = [
        Intent(
            kind="tool", tool="image.generate", arguments={}, category="walnut",
        ),
    ]
    llm = FakeLLM(intents={goal: script})

    intent = await llm.next_step(goal, tools=[], history=[])

    assert intent.category == "walnut"


async def test_fakellm_next_step_returns_required_counts_from_the_script():
    goal = "Generate 10 pictures"
    script = [
        Intent(
            kind="tool", tool="image.generate", arguments={},
            required_tools=["image.generate"], required_counts={"image.generate": 10},
        ),
    ]
    llm = FakeLLM(intents={goal: script})

    intent = await llm.next_step(goal, tools=[], history=[])

    assert intent.required_counts == {"image.generate": 10}


async def test_fakellm_next_step_records_goal_and_history():
    llm = FakeLLM()
    history = [{"tool": "a", "arguments": {}, "result": "ok"}]

    await llm.next_step("Goal", tools=[], history=history)

    assert llm.step_calls == [
        {
            "goal": "Goal", "history": history, "plan_status": None, "stagnation_hint": None,
            "system_prompt_extra": None, "thread_context": None, "tools": [],
        }
    ]


async def test_fakellm_next_step_records_plan_status():
    llm = FakeLLM()

    await llm.next_step("Goal", tools=[], history=[], plan_status="Still open: test.b")

    assert llm.step_calls[0]["plan_status"] == "Still open: test.b"


async def test_fakellm_next_step_records_stagnation_hint():
    llm = FakeLLM()

    await llm.next_step(
        "Goal", tools=[], history=[], stagnation_hint="2 duplicates in a row"
    )

    assert llm.step_calls[0]["stagnation_hint"] == "2 duplicates in a row"


async def test_fakellm_next_step_stagnation_hint_default_none():
    llm = FakeLLM()

    await llm.next_step("Goal", tools=[], history=[])

    assert llm.step_calls[0]["stagnation_hint"] is None


async def test_fakellm_next_step_records_system_prompt_extra():
    llm = FakeLLM()

    await llm.next_step("Goal", tools=[], history=[], system_prompt_extra="Be brief.")

    assert llm.step_calls[0]["system_prompt_extra"] == "Be brief."


async def test_fakellm_next_step_system_prompt_extra_default_none():
    llm = FakeLLM()

    await llm.next_step("Goal", tools=[], history=[])

    assert llm.step_calls[0]["system_prompt_extra"] is None


async def test_fakellm_next_step_records_thread_context():
    llm = FakeLLM()

    await llm.next_step(
        "Goal", tools=[], history=[],
        thread_context="Earlier messages in this chat:\nuser: Hi",
    )

    assert llm.step_calls[0]["thread_context"] == "Earlier messages in this chat:\nuser: Hi"


async def test_fakellm_next_step_thread_context_default_none():
    llm = FakeLLM()

    await llm.next_step("Goal", tools=[], history=[])

    assert llm.step_calls[0]["thread_context"] is None


async def test_fakellm_reply_records_system_prompt_extra_separately():
    llm = FakeLLM()
    history = [{"role": "user", "content": "Hello"}]

    async for _ in llm.reply(history, system_prompt_extra="Be brief."):
        pass

    assert llm.calls == [history]  # the existing shape stays unchanged
    assert llm.system_prompt_calls == ["Be brief."]


async def test_fakellm_reply_system_prompt_calls_default_none():
    llm = FakeLLM()

    async for _ in llm.reply([{"role": "user", "content": "Hello"}]):
        pass

    assert llm.system_prompt_calls == [None]


async def test_next_step_keeps_the_system_message_fixed_so_the_model_server_can_reuse_it(monkeypatch):
    # Measured 2026-12-11 (Gemma 4 12B, llama.cpp): with the chat context and the steps inside the system message,
    # every decision re-read ~9000 tokens (3.9 s); with them in the user message at the end, 0.6 s.
    import httpx
    from assistant import llm as llm_module

    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        content = json.dumps({"kind": "conversation", "reason": "r"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(llm_module.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(answer)))
    tools = [ToolDefinition(name="web.search", description="search", schema={"type": "object"}, function=lambda: None)]
    g = llm_module.GatewayLLM(gateway_url="http://gw", model="m")
    await g.next_step("Hallo", tools, history=[])
    await g.next_step("Mach ein Bild", tools,
                      history=[{"ordinal": 0, "tool": "web.search", "arguments": {}, "result": "x"}],
                      plan_status="1 of 2", stagnation_hint="again", thread_context="earlier: a picture")
    first, second = (p["messages"] for p in sent)
    assert first[0] == second[0] and first[0]["role"] == "system"
    assert second[-1]["role"] == "user"
    for part in ("Mach ein Bild", "earlier: a picture", "1 of 2", "again", "web.search({}) -> x"):
        assert part in second[-1]["content"]
