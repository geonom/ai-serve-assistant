"""Small helper for formatting SSE events from multi-line HTML."""


def sse_event(event: str, data: str) -> str:
    lines = data.splitlines() or [""]
    payload = "\n".join(f"data: {line}" for line in lines)
    return f"event: {event}\n{payload}\n\n"
