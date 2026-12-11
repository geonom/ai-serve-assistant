from datetime import datetime, timedelta, timezone

from assistant.web import timefmt as timefmt_module

NOW = datetime(2026, 8, 6, 17, 0, 0, tzinfo=timezone.utc)


def _ago(seconds: float) -> str:
    return (NOW - timedelta(seconds=seconds)).isoformat()


def test_just_now():
    assert timefmt_module.format_time(_ago(10), now=NOW) == "just now"


def test_one_minute_singular():
    assert timefmt_module.format_time(_ago(65), now=NOW) == "1 minute ago"


def test_several_minutes_plural():
    assert timefmt_module.format_time(_ago(5 * 60), now=NOW) == "5 minutes ago"


def test_one_hour_singular():
    assert timefmt_module.format_time(_ago(3600), now=NOW) == "1 hour ago"


def test_several_hours_plural():
    assert timefmt_module.format_time(_ago(3 * 3600), now=NOW) == "3 hours ago"


def test_yesterday():
    assert timefmt_module.format_time(_ago(26 * 3600), now=NOW) == "yesterday"


def test_several_days():
    assert timefmt_module.format_time(_ago(3 * 86400), now=NOW) == "3 days ago"


def test_from_one_week_shows_date():
    assert timefmt_module.format_time(_ago(10 * 86400), now=NOW) == "2026-07-27"


def test_broken_timestamp_falls_back_to_raw_text():
    assert timefmt_module.format_time("not-a-date", now=NOW) == "not-a-date"


def test_format_datetime_absolute():
    # The deletion log (a compliance record) wants a fixed date, not a relative one that "drifts" when read later.
    assert timefmt_module.format_datetime("2026-08-06T17:37:08.980032+00:00") == "2026-08-06 17:37"


def test_format_datetime_broken_timestamp_falls_back():
    assert timefmt_module.format_datetime("not-a-date") == "not-a-date"
