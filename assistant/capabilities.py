"""Capabilities: follow-up actions that run automatically after a successful
tool step -- checks, exports, later perhaps sync/calendar or the like. Unlike
tools they are NOT called by the model but triggered automatically by the job
loop (job_runner.py) when trigger(step, result) applies.

trigger deliberately checks against the RESULT (e.g. an artifact's mime), not
against a hard-coded tool name -- it reacts to what actually came about, so a
future tool with the same output type is covered automatically. A finding
flows back to the model through the same history channel as diffs, and the
model can react to it itself.

Deliberately still WITHOUT capabilities with real side effects (export to
external systems, calendar/sync) and without an on/off switch per capability
-- the mechanism carries that (new entries are plain @capability
registrations), it just isn't built yet."""
import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser

from assistant.jobs import JobStep
from assistant.tools.registry import Context, Result


@dataclass(frozen=True)
class CapabilityResult:
    ok: bool
    message: str


@dataclass(frozen=True)
class CapabilityDefinition:
    name: str
    description: str
    trigger: Callable[[JobStep, Result], bool]
    function: Callable[[Context, Result], CapabilityResult]


_REGISTRY: list[CapabilityDefinition] = []


def capability(*, name: str, description: str, trigger: Callable[[JobStep, Result], bool]):
    def decorator(function: Callable[[Context, Result], CapabilityResult]):
        _REGISTRY.append(CapabilityDefinition(
            name=name, description=description, trigger=trigger, function=function,
        ))
        return function
    return decorator


def matching(step: JobStep, result: Result) -> list[CapabilityDefinition]:
    return [c for c in _REGISTRY if c.trigger(step, result)]


def _has_mime(result: Result, mime: str) -> bool:
    return any(a.mime == mime for a in result.artifacts)


@capability(
    name="table.check_csv_well_formed",
    description="Checks a newly created or updated CSV file for a consistent number of columns per row.",
    trigger=lambda step, result: _has_mime(result, "text/csv"),
)
def _check_csv(ctx: Context, result: Result) -> CapabilityResult:
    file = result.artifacts[0]
    text = ctx.storage.read_content(file.id).decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return CapabilityResult(ok=True, message="Empty CSV -- nothing to check.")
    expected = len(rows[0])
    for i, row in enumerate(rows[1:], start=2):
        if len(row) != expected:
            return CapabilityResult(
                ok=False,
                message=f"Row {i} has {len(row)} columns, the header row has {expected}.",
            )
    return CapabilityResult(ok=True, message=f"{len(rows)} rows, {expected} columns throughout.")


class _TagBalanceParser(HTMLParser):
    # Deliberately no XML parser (real HTML is no valid XML) and no new
    # dependency (bs4 or the like) -- a simple open/close stack is enough to
    # catch the most obvious class of error (a forgotten </div> or the like)
    # without rebuilding HTML5's full error tolerance.
    _SELF_CLOSING = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.error: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag not in self._SELF_CLOSING:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self._SELF_CLOSING:
            return
        if not self.stack or self.stack[-1] != tag:
            if self.error is None:
                still_open = self.stack[-1] if self.stack else "(nothing open)"
                self.error = f"</{tag}> without a matching opening tag (last open: {still_open})"
            return
        self.stack.pop()


@capability(
    name="document.check_html_valid",
    description="Checks a newly created or updated HTML file for balanced tags.",
    trigger=lambda step, result: _has_mime(result, "text/html"),
)
def _check_html(ctx: Context, result: Result) -> CapabilityResult:
    file = result.artifacts[0]
    html = ctx.storage.read_content(file.id).decode("utf-8")
    parser = _TagBalanceParser()
    parser.feed(html)
    if parser.error:
        return CapabilityResult(ok=False, message=parser.error)
    if parser.stack:
        return CapabilityResult(ok=False, message=f"Unclosed tags: {', '.join(parser.stack)}")
    return CapabilityResult(ok=True, message="Tags balanced.")
