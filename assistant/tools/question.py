"""question.ask: a perfectly normal plan step, not a special case -- "asking back instead" is a regular plan step.
Purely reading: it only asks a question and changes nothing. job_runner.py treats its execution like "done", because
there is nothing sensible left to do until the person answers."""
from assistant.tools.registry import Context, Result, tool


@tool(
    name="question.ask",
    description=(
        "Asks the user a follow-up question when the goal cannot sensibly be worked on "
        "without further details. Ends the current job until the user answers."
    ),
    schema={
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
    },
    role="reader",
    writes=False,
    label="Ask a question",
    history="Asking a follow-up question …",
)
def ask(ctx: Context, question: str) -> Result:
    return Result(summary=question, data={"question": question})
