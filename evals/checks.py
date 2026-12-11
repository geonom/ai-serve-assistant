"""Reusable assertion building blocks for scenario checks.

Every check is a pure function that takes a RunResult (see evals/runtime.py) and returns (passed: bool, detail: str)
-- diagnosable, not just a silent True/False.
"""
import re

from evals.runtime import RunResult


def artifact_count_from_tool(result: RunResult, tool: str, expected: int) -> tuple[bool, str]:
    hits = [s for s in result.steps if s.tool == tool and s.status == "done"]
    count = sum(len((s.result or {}).get("artifacts") or []) for s in hits)
    passed = count == expected
    return passed, f"{count} artifacts from {tool} (expected: {expected})"


def no_unwanted_tool_called(result: RunResult, forbidden_prefixes: list[str]) -> tuple[bool, str]:
    hits = [
        s.tool for s in result.steps
        if any(s.tool.startswith(p) for p in forbidden_prefixes) and not s.tool.startswith("system.")
    ]
    passed = not hits
    return passed, f"unwanted calls: {hits}" if hits else "no unwanted calls"


def tool_called_batched(result: RunResult, tool: str, arg_name: str) -> tuple[bool, str]:
    # Checks that ONE call of the tool used the batch parameter (e.g. `pairs` for table.compare) instead of being
    # called several times one by one or (worse) being used less often than needed and the rest made up.
    calls = [s for s in result.steps if s.tool == tool and s.status == "done"]
    batched = [s for s in calls if arg_name in (s.arguments or {})]
    if not calls:
        return False, f"{tool} was not called at all"
    if len(calls) > 1 and not batched:
        return False, f"{tool} was called {len(calls)}x one by one instead of batched with {arg_name}"
    if batched:
        entries = len(batched[0].arguments[arg_name])
        return True, f"{tool} called once, batched with {entries} entries in {arg_name}"
    return True, f"{tool} called once (no batch needed)"


def numbers_match(result: RunResult, tool: str, expected_values: list) -> tuple[bool, str]:
    # Checks whether the numbers the model gave/took over in a tool call's arguments match the ground truth exactly
    # (e.g. values read from a document).
    hits = [s for s in result.steps if s.tool == tool and s.status == "done"]
    if not hits:
        return False, f"{tool} was not called successfully"
    found = set()
    for s in hits:
        found.update(_numbers_in(s.arguments))
        found.update(_numbers_in(s.result))
    missing = [v for v in expected_values if v not in found]
    passed = not missing
    return passed, f"missing/wrong values: {missing}" if missing else "all expected values found"


def report_contains_numbers(result: RunResult, tools: list[str], expected_values: list) -> tuple[bool, str]:
    # Reads the actual content of the last generated report file (PDF/Markdown/HTML -- which of the text tools the
    # model picked is deliberately left open) and checks that the expected numbers occur in it as text -- not only in
    # the tool arguments, but in the text actually produced.
    hits = [s for s in result.steps if s.tool in tools and s.status == "done"]
    if not hits:
        return False, f"none of {tools} was called successfully"
    last = hits[-1]
    artifacts = (last.result or {}).get("artifacts") or []
    if not artifacts:
        return False, f"{last.tool} produced no artifact"
    text = _read_artifact_text(result.storage, artifacts[-1]["file_id"], artifacts[-1]["name"])
    missing = [str(v) for v in expected_values if str(v) not in text]
    passed = not missing
    return passed, f"values missing in the report ({last.tool}): {missing}" if missing else \
        f"all expected values in the report ({last.tool})"


def file_id_referenced(result: RunResult, file_id: str) -> tuple[bool, str]:
    # Checks whether a particular file_id occurs anywhere in the tool arguments of a successful step (e.g. the
    # "right" image for a choice question).
    for s in result.steps:
        if s.status != "done":
            continue
        if file_id in _strings_in(s.arguments):
            return True, f"file_id referenced in {s.tool}"
    return False, "file_id not referenced in any successful step"


def _strings_in(structure) -> set[str]:
    found = set()
    if isinstance(structure, dict):
        for v in structure.values():
            found.update(_strings_in(v))
    elif isinstance(structure, list):
        for v in structure:
            found.update(_strings_in(v))
    elif isinstance(structure, str):
        found.add(structure)
    return found


def correct_item_chosen(
    result: RunResult, message_index: int, file_id: str, filename_keyword: str,
) -> tuple[bool, str]:
    # For choice questions the model may plausibly answer either as a job (a tool call with the real file_id) OR as
    # plain conversation (a prose reply without a tool call). Found live: an image choice question was answered as
    # conversation, where a prose reply naturally names the (human-readable) file name, not the raw file_id.
    reply = result.conversation_replies.get(message_index, "")
    if filename_keyword.lower() in reply.lower():
        return True, f"named in the conversation reply: {filename_keyword!r}"
    passed, detail = file_id_referenced(result, file_id)
    if passed:
        return True, detail
    return False, f"referenced neither in the conversation reply (message {message_index}) nor in tool arguments"


def correct_item_in_user_reply(
    result: RunResult, message_index: int, file_id: str, filename_keyword: str,
) -> tuple[bool, str]:
    # Like correct_item_chosen, but reads the answer the person really sees (llm.reply(), see RunResult.user_replies)
    # instead of the decision's one-sentence reason. Not in the German original -- an extra check of the port.
    if message_index not in result.user_replies:
        return correct_item_chosen(result, message_index, file_id, filename_keyword)
    reply = result.user_replies[message_index]
    if filename_keyword.lower() in reply.lower() or file_id in reply:
        return True, f"named in the reply the person sees: {filename_keyword!r}"
    return False, f"not named in the reply the person sees (message {message_index})"


def finished_without_human_hint(result: RunResult) -> tuple[bool, str]:
    if result.timed_out:
        return False, "timed out"
    if result.intervention_needed:
        return False, "manual intervention needed (stagnation pause)"
    # "conversation"/"done" (already at the first decision) are legitimate results that do NOT count as an
    # intervention -- e.g. a correctly answered choice question needs no job. Only a missing result
    # (stagnation/timeout, handled above) counts as a failure.
    acceptable = {"done", "conversation"}
    all_acceptable = all(s in acceptable for s in result.job_status_per_message)
    return all_acceptable, f"job status per message: {result.job_status_per_message}"


def transcript_contains_phrases(result: RunResult, phrases: list[str]) -> tuple[bool, str]:
    # media.transcribe stores the transcript as a .txt artifact and does NOT return it through Result.data -- the text
    # comes from the file itself.
    hits = [s for s in result.steps if s.tool == "media.transcribe" and s.status == "done"]
    if not hits:
        return False, "media.transcribe was not called successfully"
    text = ""
    for s in hits:
        for a in (s.result or {}).get("artifacts") or []:
            text += _read_artifact_text(result.storage, a["file_id"], a["name"])
    missing = [p for p in phrases if p.lower() not in text.lower()]
    passed = not missing
    return passed, f"missing key phrases: {missing}" if missing else "all key phrases found"


def _numbers_in(structure) -> set[str]:
    found = set()
    if isinstance(structure, dict):
        for v in structure.values():
            found.update(_numbers_in(v))
    elif isinstance(structure, list):
        for v in structure:
            found.update(_numbers_in(v))
    elif isinstance(structure, (int, float)):
        found.add(str(structure))
    elif isinstance(structure, str):
        found.update(re.findall(r"-?\d+(?:[.,]\d+)?", structure))
    return found


def _read_artifact_text(storage, file_id: str, name: str) -> str:
    content = storage.read_content(file_id)
    if name.endswith(".pdf"):
        import io

        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(content))
        return "".join(p.extract_text() for p in reader.pages)
    return content.decode("utf-8", errors="replace")
