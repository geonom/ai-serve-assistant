"""Tests for evals/run.py's summary logic and evals/summarize.py (no gateway needed)."""
import json

from evals.run import _print_summary
from evals.summarize import from_german, read_rows, summarize


def _row(scenario, repetition, checks, error=None):
    return {"scenario": scenario, "repetition": repetition, "error": error, "checks": checks}


def test_aborted_repetition_does_not_skew_the_pass_rate(capsys):
    # Found live: a gateway restart in the middle of the baseline run aborted several repetitions with ConnectError
    # BEFORE a single check had a fair chance -- without the split that looked like a dramatic drop in reliability,
    # but was a pure infrastructure failure.
    rows = [
        _row("x", 0, [{"name": "p", "passed": True, "detail": "ok"}]),
        _row("x", 1, [{"name": "p", "passed": False, "detail": "run aborted: ConnectError"}],
             error="ConnectError: All connection attempts failed"),
    ]

    _print_summary(rows)
    output = capsys.readouterr().out

    assert "p: 1/1" in output  # only the valid repetition counts
    assert "1 of 2 repetitions aborted early" in output


def test_no_warning_without_aborted_repetitions(capsys):
    rows = [_row("x", 0, [{"name": "p", "passed": True, "detail": "ok"}])]

    _print_summary(rows)
    output = capsys.readouterr().out

    assert "aborted" not in output
    assert "p: 1/1" in output


def test_all_repetitions_aborted_shows_a_note_instead_of_an_empty_rate(capsys):
    rows = [_row("x", 0, [{"name": "p", "passed": False, "detail": "…"}], error="Timeout")]

    _print_summary(rows)
    output = capsys.readouterr().out

    assert "no valid repetitions" in output


def test_german_original_rows_line_up_with_english_ones(tmp_path):
    german_dir = tmp_path / "ergebnisse"
    german_dir.mkdir()
    (german_dir / "2026-08-08.jsonl").write_text(json.dumps({
        "zeitstempel": "t", "szenario": "statistik_vergleich", "wiederholung": 0, "fehlermeldung": None,
        "zeitueberschreitung": False, "job_status_je_nachricht": ["fertig", "wartet_auf_bestaetigung"],
        "schritte": [{"ordinal": 0, "werkzeug": "tabelle.vergleichen", "status": "fertig", "fehler": None}],
        "pruefungen": [{"name": "vergleich_gebuendelt", "bestanden": True, "detail": "…"}],
    }) + "\n", encoding="utf-8")
    english_dir = tmp_path / "results"
    english_dir.mkdir()
    (english_dir / "2026-12-10.jsonl").write_text(json.dumps(_row(
        "statistics_comparison", 0, [{"name": "comparison_batched", "passed": False, "detail": "…"}],
    )) + "\n", encoding="utf-8")

    data = summarize(read_rows([german_dir, english_dir], since=None))

    assert data == {"statistics_comparison": {"comparison_batched": {
        "2026-08-08 (de)": [True], "2026-12-10": [False],
    }}}


def test_from_german_translates_steps_and_statuses():
    row = from_german({
        "szenario": "bilder_kategorien", "job_status_je_nachricht": ["gespraech"],
        "schritte": [{"ordinal": 0, "werkzeug": "bild.erzeugen", "status": "fehler", "fehler": "x"}],
        "pruefungen": [],
    })

    assert row["scenario"] == "image_categories"
    assert row["job_status_per_message"] == ["conversation"]
    assert row["steps"] == [{"ordinal": 0, "tool": "image.generate", "status": "failed", "error": "x"}]
