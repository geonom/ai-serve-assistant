"""Human-readable times instead of raw ISO 8601 (UX review: the activity feed showed e.g.
"2026-08-06T17:37:08.980222+00:00" -- unreadable for non-technical people). Registered as Jinja filters, see
assistant/web/app.py; the filters follow the page's language (German pages: 06.08.2026, English: 2026-08-06)."""
from datetime import datetime, timezone

from jinja2 import pass_context

DATE_FORMATS = {"de": "%d.%m.%Y", "en": "%Y-%m-%d"}
DATETIME_FORMATS = {"de": "%d.%m.%Y %H:%M", "en": "%Y-%m-%d %H:%M"}


def _relative_en(seconds: float) -> str | None:
    if seconds < 60:
        return "just now"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    hours = int(seconds // 3600)
    if hours < 24:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = int(seconds // 86400)
    if days == 1:
        return "yesterday"
    if days < 7:
        return f"{days} days ago"
    return None


def _relative_de(seconds: float) -> str | None:
    # The wording of the German app this was ported from, so German pages read as before.
    if seconds < 60:
        return "gerade eben"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"vor {minutes} Minute{'n' if minutes != 1 else ''}"
    hours = int(seconds // 3600)
    if hours < 24:
        return f"vor {hours} Stunde{'n' if hours != 1 else ''}"
    days = int(seconds // 86400)
    if days == 1:
        return "gestern"
    if days < 7:
        return f"vor {days} Tagen"
    return None


def format_time(iso_timestamp: str, now: datetime | None = None, lang: str = "en") -> str:
    try:
        moment = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return iso_timestamp
    now = now or datetime.now(timezone.utc)
    seconds = (now - moment).total_seconds()
    relative = (_relative_de if lang == "de" else _relative_en)(seconds)
    return relative or moment.strftime(DATE_FORMATS.get(lang, DATE_FORMATS["en"]))


def format_datetime(iso_timestamp: str, lang: str = "en") -> str:
    # For records/logs (e.g. the deletion log): a fixed date instead of a relative one that drifts when read later.
    try:
        moment = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return iso_timestamp
    return moment.strftime(DATETIME_FORMATS.get(lang, DATETIME_FORMATS["en"]))


@pass_context
def time_filter(ctx, iso_timestamp: str) -> str:
    from assistant.web.i18n import context_language
    return format_time(iso_timestamp, lang=context_language(ctx))


@pass_context
def datetime_filter(ctx, iso_timestamp: str) -> str:
    from assistant.web.i18n import context_language
    return format_datetime(iso_timestamp, lang=context_language(ctx))
