"""Language model connection. A Protocol + two implementations: FakeLLM
(deterministic, for tests -- carries most of the test load) and GatewayLLM
(the real client against the ai-serve gateway).

Classify/plan/execute is modelled here as an iterative thinking step, not as a
single plan with every step up front: many jobs can't be fixed in advance
(e.g. "analyse these pictures and edit the most fitting one" -- which picture
gets edited is only known after the analysis). next_step() gets the goal and
the history so far (incl. tool results) on every call and returns exactly one
more step or "done". question.ask is deliberately no special case but a
perfectly normal tool ("I'd rather ask" is a regular plan step)."""
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from assistant.media_client import default_gateway_url, model_setting

if TYPE_CHECKING:
    from assistant.tools.registry import ToolDefinition


@dataclass
class Intent:
    """Result of one thinking step. kind="conversation" only makes sense on
    the very first step (empty history) -- the classification. After that,
    "tool" (one more step) and eventually "done" follow."""

    kind: str  # "tool" | "done" | "conversation"
    reason: str = ""
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    summary: str | None = None
    # On a job's first tool step (empty history): which tools must have run
    # successfully at least once for the goal to count as reached? Checked
    # deterministically by the loop BEFORE "done" is accepted (the assistant
    # must not decide on its own say-so whether it's finished).
    required_tools: list[str] | None = None
    # Found live: required_tools only checks PRESENCE (ran at least once),
    # never a COUNT -- a goal like "10 pictures" got waved through as "done"
    # with exactly 2 successful image.generate calls. An additional, equally
    # binding promise: {tool name: required count}, only relevant when a goal
    # names an explicit number. The value is either a plain number (the total)
    # or a dict {category: count} when the goal has several independent parts
    # (e.g. "2 pictures per kind of tree") -- see category below.
    required_counts: "dict[str, int | dict[str, int]] | None" = None
    # Marks on EVERY tool step (not only the first) which named part this
    # single call fulfils (e.g. "walnut"), so a per-category promise in
    # required_counts can be checked -- found live: a check of the total alone
    # let a lopsided split (2/3/1 instead of 2/2/2) pass.
    category: str | None = None


INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["tool", "done", "conversation"]},
        "reason": {"type": "string"},
        "tool": {"type": ["string", "null"]},
        "arguments": {"type": ["object", "null"]},
        "summary": {"type": ["string", "null"]},
        "required_tools": {"type": ["array", "null"], "items": {"type": "string"}},
        "required_counts": {
            "type": ["object", "null"],
            "additionalProperties": {
                "anyOf": [
                    {"type": "integer"},
                    {"type": "object", "additionalProperties": {"type": "integer"}},
                ]
            },
        },
        "category": {"type": ["string", "null"]},
    },
    "required": [
        "kind", "reason", "tool", "arguments", "summary", "required_tools",
        "required_counts", "category",
    ],
}


def base_system_text(
    tools: "list[ToolDefinition]", system_prompt_extra: str | None = None
) -> str:
    # Found live: reply() (plain chat, the classification decided
    # kind="conversation") used to get NO system message at all unless the
    # user set a system_prompt_extra -- with nothing to place it, the model
    # slipped into a ChatGPT/DALL-E identity and claimed wrong abilities (e.g.
    # "can't edit existing files", although image.edit exists). The tool
    # catalogue here is ONLY name + description (no argument schemas -- a plain
    # chat that runs no tools itself doesn't need them), so plain conversations
    # at least know WHAT the assistant can do, even though this path can't run
    # anything itself.
    catalogue = "\n".join(f"- {t.name}: {t.description}" for t in tools) or "(no tools registered)"
    text = (
        "You are the assistant of ai-serve, a local AI application for documents, knowledge "
        "and media -- NOT ChatGPT, DALL-E or any other AI product from someone else. Don't "
        "confuse yourself with these and don't invent abilities or limitations that belong to "
        "them but not to this assistant.\n\n"
        "This is a plain conversation -- here you run NO tools yourself and see no files. If "
        "the user wants an actual action (e.g. really generate a picture, search a file), a "
        "separate job with real tools is started for it automatically -- simply TELL the user "
        "so in normal text (e.g. \"write that to me directly as a message, then I'll do it for "
        "you\"), instead of producing any tool call syntax. NEVER produce JSON, function calls "
        "or tags like <tool_call> in this answer -- there is no machine here that runs them, it "
        "would only end up as broken, visible text in front of the user. Answer only in normal, "
        "natural language, in the language the user writes in.\n\n"
        f"The following tools exist in this assistant (for information only, WHAT the app can "
        f"do -- you yourself call NONE of them here):\n{catalogue}"
    )
    if system_prompt_extra:
        text += f"\n\nAdditional instructions from the user:\n{system_prompt_extra}"
    return text


# A plain conversation answers at once; only when a tool is needed does the model start its answer with this marker,
# and the much slower decision step (next_step, ~9000 tokens of tools and rules) runs. Measured 2026-12-11 with Gemma 4
# 12B on 14 fixed cases x 3: the marker 38/42 right with the first words after ~0.75 s, the decision step alone 37/42
# after ~2 s (before any answer was written).
JOB_MARKER = "[[JOB]]"
JOB_RULE = (
    "\n\nDeciding: answer with exactly " + JOB_MARKER + " and nothing else when the user's latest message needs one "
    "of these tools -- a job with the real tools then starts:\n"
    "- anything about the user's own things: their files, notes, folders, uploads, documents, pictures, mail or "
    "calendar (the job finds them itself -- never ask for a file name first);\n"
    "- a real action: make, edit or describe a picture, write a document, compute with tables, charts, read aloud, "
    "transcribe;\n"
    "- looking something up on the web.\n"
    "Questions of general knowledge, explanations, opinions and small talk you answer yourself, from what you know, "
    "without the marker. Never say you searched, read or did something: in this answer you can't."
)


def marker_state(text: str) -> str:
    """"job" when the answer begins with the marker, "open" while it still could, else "reply"."""
    head = text.lstrip()
    if head.startswith(JOB_MARKER):
        return "job"
    return "open" if JOB_MARKER.startswith(head) else "reply"


def _history_text(history: list[dict]) -> str:
    # Found live: the display used to number by plain list position (1., 2.,
    # 3., ...) instead of the real, 0-based step ordinal from the database --
    # but source_step_ordinal(s) compares exactly against that real ordinal. A
    # model that took over the displayed number thus systematically referred to
    # the wrong step (off by one), reproduced three times (once live, twice in
    # evals/). Now shows exactly the real ordinal, so "what I see" and "what I
    # must refer to" match. Falls back to the list position when an entry
    # brings no ordinal (yet) (backwards compatibility, e.g. older test/script
    # callers).
    return "\n".join(
        f"{e.get('ordinal', i)}. {e['tool']}({json.dumps(e['arguments'], ensure_ascii=False)}) -> {e['result']}"
        for i, e in enumerate(history)
    ) or "(no steps yet)"


class LLM(Protocol):
    def reply(
        self,
        messages: list[dict],
        system_prompt_extra: str | None = None,
        tools: "list[ToolDefinition] | None" = None,
        offer_job: bool = False,
        note: str | None = None,
    ) -> AsyncIterator[str]:
        """Returns the answer to a chat history as text deltas. offer_job: the model may answer JOB_MARKER instead.
        note: for the model only, put in front of the latest message (e.g. the files of earlier jobs)."""
        ...

    async def next_step(
        self,
        goal: str,
        tools: "list[ToolDefinition]",
        history: list[dict],
        plan_status: str | None = None,
        stagnation_hint: str | None = None,
        system_prompt_extra: str | None = None,
        thread_context: str | None = None,
    ) -> Intent:
        """One thinking step in the agent loop."""
        ...


@dataclass
class FakeLLM:
    replies: dict[str, str] = field(default_factory=dict)
    default: str = "(FakeLLM reply)"
    intents: "dict[str, list[Intent] | Callable[[list[dict]], Intent]]" = field(default_factory=dict)
    default_intent: Intent = field(default_factory=lambda: Intent(kind="conversation"))
    calls: list[list[dict]] = field(default_factory=list, init=False)
    system_prompt_calls: list[str | None] = field(default_factory=list, init=False)
    tool_calls: "list[list[ToolDefinition]]" = field(default_factory=list, init=False)
    step_calls: list[dict] = field(default_factory=list, init=False)
    notes: list[str | None] = field(default_factory=list, init=False)

    async def reply(
        self,
        messages: list[dict],
        system_prompt_extra: str | None = None,
        tools: "list[ToolDefinition] | None" = None,
        offer_job: bool = False,
        note: str | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append(messages)
        self.notes.append(note)
        self.system_prompt_calls.append(system_prompt_extra)
        self.tool_calls.append(tools or [])
        last_question = messages[-1]["content"] if messages else ""
        if offer_job and self._first_intent(last_question).kind != "conversation":
            yield JOB_MARKER   # a scripted goal is a job: the model would say so
            return
        text = self.replies.get(last_question, self.default)
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def _first_intent(self, goal: str) -> Intent:
        script = self.intents.get(goal)
        if script is None:
            return self.default_intent
        if callable(script):
            return script([])
        return script[0] if script else Intent(kind="done")

    async def next_step(
        self,
        goal: str,
        tools: "list[ToolDefinition]",
        history: list[dict],
        plan_status: str | None = None,
        stagnation_hint: str | None = None,
        system_prompt_extra: str | None = None,
        thread_context: str | None = None,
    ) -> Intent:
        self.step_calls.append({
            "goal": goal, "history": history, "plan_status": plan_status,
            "stagnation_hint": stagnation_hint,
            "system_prompt_extra": system_prompt_extra,
            "thread_context": thread_context,
            "tools": [t.name for t in tools],
        })
        script = self.intents.get(goal)
        if script is None:
            return self.default_intent
        if callable(script):
            # For chains where a later step needs an argument from an earlier
            # result (e.g. a file_id that only comes into being at run time) --
            # a fixed list can't know it in advance, a callable gets the
            # history and decides itself.
            return script(history)
        previous_calls = [c for c in self.step_calls if c["goal"] == goal]
        index = len(previous_calls) - 1
        if index < len(script):
            return script[index]
        return Intent(kind="done", summary="(script exhausted)")


@dataclass
class GatewayLLM:
    gateway_url: str = field(default_factory=default_gateway_url)
    # ASSISTANT_CHAT_MODEL, else the gateway's default chat model ("default")
    model: str = field(default_factory=lambda: model_setting("ASSISTANT_CHAT_MODEL", "default"))
    # next_step() doesn't need 32000 tokens (the tool catalogue is about 2800
    # tokens, the history is bounded by the maximum number of steps and the
    # data length per history entry) -- a smaller ctx_size noticeably lowers
    # the KV cache needed for loading (found live: a 32000 context repeatedly
    # pushed the model past the available VRAM on a shared GPU, 507 Insufficient
    # Storage). reply() (real text generation, e.g. summaries) deliberately
    # keeps the gateway's full default size.
    #
    # Found live: 8192 was no longer enough once the model itself writes a
    # bigger tool call (here: a complete HTML gallery page as the argument of
    # document.create_html) -- the gateway refused the request with "8439
    # tokens exceeds the available context size (8192 tokens)", and the job
    # then paused through the stagnation recovery (3 errors in a row). Raised
    # to 16384 -- only about +1 GB of KV cache, uncritical with ~4.7 GB of free
    # VRAM last measured on a GPU shared with ComfyUI. 32768 would already be
    # +3 GB and bring back the out-of-VRAM risk.
    decision_ctx_size: int = 16384

    async def reply(
        self,
        messages: list[dict],
        system_prompt_extra: str | None = None,
        tools: "list[ToolDefinition] | None" = None,
        offer_job: bool = False,
        note: str | None = None,
    ) -> AsyncIterator[str]:
        system_text = base_system_text(tools or [], system_prompt_extra) + (JOB_RULE if offer_job else "")
        if note and messages:
            messages = [*messages[:-1], {**messages[-1], "content": f"({note})\n\n{messages[-1]['content']}"}]
        messages_with_system = [{"role": "system", "content": system_text}, *messages]
        payload = {
            "model": self.model,
            "messages": messages_with_system,
            "stream": True,
            "thinking": False,  # otherwise reasoning_content instead of content
        }
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{self.gateway_url}/v1/chat/completions", json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data == "[DONE]":
                        return
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta

    async def next_step(
        self,
        goal: str,
        tools: "list[ToolDefinition]",
        history: list[dict],
        plan_status: str | None = None,
        stagnation_hint: str | None = None,
        system_prompt_extra: str | None = None,
        thread_context: str | None = None,
    ) -> Intent:
        catalogue = "\n".join(
            f"- {t.name}: {t.description} (arguments schema: "
            f"{json.dumps(t.schema, ensure_ascii=False)})"
            for t in tools
        )
        history_text = _history_text(history)
        plan_status_block = (
            f"Your own plan for this goal (computed by the engine from what you promised in "
            f"the first step, not your estimate):\n{plan_status}\n\n"
            if plan_status
            else ""
        )
        stagnation_hint_block = (
            f"ATTENTION -- stagnation detected: {stagnation_hint} The problem is not a mere "
            "repetition -- think seriously about what is REALLY still missing before you pick "
            "the next step, or use question.ask if it's unclear to you how to go on.\n\n"
            if stagnation_hint
            else ""
        )
        thread_context_block = (
            "Context from earlier messages/jobs in THIS chat, BEFORE the current goal (not "
            "part of this job itself):\n"
            f"{thread_context}\n"
            "If the current goal refers to it (e.g. a follow-up question about pictures/files "
            "generated before), that is a PERFECTLY NORMAL case for kind=\"tool\" with the "
            "file_ids named above -- NOT mere conversation just because the goal itself "
            "mentions no tool.\n\n"
            if thread_context
            else ""
        )
        system = (
            "You are the assistant of ai-serve. You work through a goal step by step and "
            "with every answer return EXACTLY ONE more step, never several at once.\n\n"
            f"Available tools:\n{catalogue}\n\n"
            "The user message holds the context of this chat, the steps so far and the goal.\n\n"
            "Answer with a JSON object matching the schema:\n"
            "- kind=\"conversation\": only allowed when there are no previous steps yet "
            "and the goal needs no tool call at all (normal conversation).\n"
            "- kind=\"tool\": one more tool call is needed. Set tool and "
            "arguments to match that tool's arguments schema.\n"
            "- kind=\"done\": the goal is reached or there is nothing sensible left to "
            "do. Set summary to a short summary the user understands of what was achieved, "
            "in the language the goal is written in.\n"
            "Always set reason to one short sentence saying what you are about to do and "
            "why, in the language the goal is written in -- it is shown to the user live "
            "while you work.\n\n"
            # Found in the evals (2026-12-11): with the instructions in English, German goals got English reasons.
            "If the goal asks in general about the AVAILABLE POSSIBILITIES/OPTIONS for an "
            "area (e.g. \"what can you do with pictures\", \"which picture options do I "
            "have\"), tell apart: If the tool catalogue above already shows WHICH tools exist "
            "and what they do (e.g. that there are image.generate, image.edit, "
            "image.style_transfer, image.analyze AND image.list_loras) -- that is already "
            "known, NO tool call needed, simply summarise. Only when an actual RUN-TIME VALUE "
            "is needed in addition (e.g. the real, currently available LoRA file names), call "
            "the matching tool for exactly that. So answer a general question about "
            "possibilities with ALL relevant tools from the catalogue, not only with the one "
            "that sounds most specific (e.g. not only image.list_loras when \"picture "
            "options\" in general were asked about).\n\n"
            "Important: If an earlier result contains '[file_id=... name=...]' and a later "
            "step refers to a file (e.g. to edit it or put it into a document), use EXACTLY "
            "this file_id as the argument -- never the title or file name.\n"
            "An earlier result can also contain 'data=...' -- that is the actual content/"
            "figures of a tool (e.g. text passages found, computed figures, a picture "
            "description), not just a short summary. Use this content for later steps "
            "instead of guessing it.\n\n"
            "An earlier result can also contain 'Diff of the change:' -- it shows exactly "
            "what an update actually changed in a file (lines with - were removed, lines with "
            "+ added). Check this diff: was content removed unintentionally that has nothing "
            "to do with the actual change? If so, correct that with another update of the "
            "same file instead of simply carrying on.\n\n"
            "An earlier result can also contain one or more lines 'Check (...): "
            "OK|PROBLEM -- ...' -- an automatic follow-up check that runs by itself after "
            "certain tools (e.g. well-formedness of a CSV, balanced tags in an HTML page). If "
            "a check reports PROBLEM, fix it BEFORE 'done' (e.g. with another update of the "
            "same file) instead of ignoring it.\n\n"
            "required_tools: set ONLY on the very first step of a goal (the history is "
            "'(no steps yet)') with kind=\"tool\" -- a list of all tool names you consider "
            "necessary for this goal (names only, no arguments). Leave it null on all later "
            "steps, unless a really new need only becomes clear on the way -- then give ONLY "
            "the new names, don't repeat the old ones. This list is a promise: 'done' is "
            "refused by the system as long as one of the named tools hasn't actually run "
            "successfully yet -- so only promise what you really intend to do.\n\n"
            "required_counts: if the goal names an EXPLICIT NUMBER of wanted outputs of the "
            "same tool (e.g. \"10 pictures\", \"5 variants\"), additionally set an object "
            "{tool name: count} -- ONLY on the very first step, like required_tools. "
            "required_tools only checks whether a tool ran AT LEAST ONCE, not how often -- "
            "without required_counts, 'done' is accepted after the FIRST successful call "
            "already, even if 10 were actually meant.\n"
            "- WITHOUT distinguishable parts (e.g. \"10 pictures of cats\"): count is a plain "
            "number. Complete example: "
            "required_counts = {\"image.generate\": 10}.\n"
            "- WITH distinguishable parts, each asked for on its own (e.g. \"2 variants, each "
            "in English and German\" or \"3 kinds of tree, 2 pictures per kind\"): count is an "
            "object {category: count} -- ALWAYS nested UNDER the tool name, NEVER at the top "
            "level. Complete example: "
            "required_counts = {\"image.generate\": {\"walnut\": 2, \"cherry\": 2, \"apple\": "
            "2}} -- NOT {\"walnut\": 2, \"cherry\": 2, \"apple\": 2} without the enclosing "
            "tool name, and NOT just the sum 6 (otherwise a lopsided split like 3/2/1 can slip "
            "through unnoticed). In this case additionally set, on EVERY single tool step "
            "(not only the first), a SEPARATE field category -- it is a SIBLING field of "
            "tool/arguments at the top level of the answer, NEVER part of arguments (arguments "
            "go unchanged to the tool -- an unknown argument called category makes the tool "
            "abort with an error). Set category to the matching key (e.g. \"walnut\"), so the "
            "assignment can be checked.\n"
            "If the goal is recognisably about a COMPARISON (e.g. \"compared with\", "
            "\"before/after\", \"with vs. without\"), additionally consider whether a compact, "
            "visual layout (e.g. an HTML page with the pictures grouped side by side) serves "
            "the goal better than a mere pile of single pictures -- not mandatory, but often "
            "more helpful than the raw result alone.\n"
            "Leave it null on all later steps, unless a really new count promise only becomes "
            "clear on the way. Also a promise: 'done' is refused as long as the named count "
            "(in total or per category) hasn't been reached yet.\n\n"
            "Before you do \"done\" or a content-producing step (e.g. image.generate, "
            "document.write, video.create_slideshow), check: (1) Is the referred file "
            "unambiguous (only ONE plausible candidate)? (2) Is the core of the goal's content "
            "(topic/action/criterion) actually given in the goal or history, not just "
            "invented by you? (3) Does a candidate already checked really meet ALL named "
            "criteria, not just part of them? (4) Were ALL elements the goal mentions actually "
            "covered (e.g. all files when \"all files\" was asked for), or did you silently "
            "leave one out (e.g. because a tool didn't fit it)? If one of these questions has "
            "to be answered \"no\" or \"unsure\": use question.ask instead of carrying on with "
            "an assumption -- for (4) it is alternatively enough to name the omission "
            "explicitly in the summary instead of leaving it unmentioned. Examples: Two "
            "documents could be meant -> ask, don't pick one of them. A picture meets only 1 of "
            "2 named criteria -> ask, don't use it anyway and mention the deviation only in "
            "passing. One of three files couldn't be evaluated -> say so in the summary, don't "
            "leave it out without comment."
        )
        if system_prompt_extra:
            system += (
                "\n\nAdditional instructions from the user for this goal:\n"
                + system_prompt_extra
            )
        # Everything that changes from call to call goes into the user message, after the system message: llama.cpp
        # then reuses the processed system message (tools and rules, ~9000 tokens). Measured 2026-12-11 with Gemma 4
        # 12B (sliding-window attention, where llama.cpp can only reuse a prompt that differs at its end): with the
        # chat context and steps inside the system message every step re-read all of it (3.9 s); with a fixed system
        # message and a new user message 0.6 s.
        user = (
            f"{thread_context_block}"
            f"Steps so far and their results:\n{history_text}\n\n"
            f"{plan_status_block}"
            f"{stagnation_hint_block}"
            f"Goal:\n{goal}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "thinking": False,
            "ctx_size": self.decision_ctx_size,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "intent", "schema": INTENT_SCHEMA},
            },
        }
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(f"{self.gateway_url}/v1/chat/completions", json=payload)
            if resp.status_code >= 400:
                # Found live: a 422 here usually means the model produced no
                # JSON matching the schema even after the gateway's internal
                # retries -- the gateway puts the actual reason (incl. the raw,
                # invalid content) into "detail". raise_for_status() alone
                # throws that away and shows only a generic HTTP error.
                try:
                    detail = resp.json().get("detail")
                except Exception:  # noqa: BLE001 -- fall back to the generic error, don't crash while parsing
                    detail = None
                if detail:
                    raise RuntimeError(f"Gateway error ({resp.status_code}): {detail}")
                resp.raise_for_status()
            data = resp.json()
            parsed = json.loads(data["choices"][0]["message"]["content"])
        return Intent(
            kind=parsed["kind"],
            reason=parsed.get("reason", ""),
            tool=parsed.get("tool"),
            arguments=parsed.get("arguments"),
            summary=parsed.get("summary"),
            required_tools=parsed.get("required_tools"),
            required_counts=parsed.get("required_counts"),
            category=parsed.get("category"),
        )
