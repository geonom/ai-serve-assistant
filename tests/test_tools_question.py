from assistant.tools import registry


def test_ask_returns_question_as_summary(ctx):
    result = registry.get("question.ask").function(ctx, question="Which format?")

    assert result.summary == "Which format?"
    assert result.data == {"question": "Which format?"}
    assert result.artifacts == []


def test_ask_is_registered_as_reading():
    d = registry.get("question.ask")
    assert d.role == "reader"
    assert d.writes is False
