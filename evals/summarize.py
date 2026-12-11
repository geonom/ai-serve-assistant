"""Shows the pass rate per scenario/check over the whole results history (evals/results/*.jsonl) -- makes
regressions visible: a check that passed throughout in an older run and fails more often in a newer one stands out.

    python -m evals.summarize [--since YYYY-MM-DD] [--results-dir DIR ...]

`--results-dir` (repeatable) adds further folders of .jsonl files, e.g. the German original's `evals/ergebnisse/`:
its rows (German keys, scenario and check names) are translated to the names used here, so both histories line up in
one table; their dates are marked "(de)".
"""
import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

# The German original's row keys, scenario names and check names -> the names used here.
GERMAN_KEYS = {
    "zeitstempel": "timestamp", "szenario": "scenario", "wiederholung": "repetition", "fehlermeldung": "error",
    "zeitueberschreitung": "timed_out", "job_status_je_nachricht": "job_status_per_message", "schritte": "steps",
    "pruefungen": "checks",
}
GERMAN_STEP_KEYS = {"werkzeug": "tool", "fehler": "error"}
GERMAN_CHECK_KEYS = {"bestanden": "passed"}
GERMAN_SCENARIOS = {
    "bilder_kategorien": "image_categories",
    "statistik_vergleich": "statistics_comparison",
    "podcast_vergleich": "podcast_comparison",
    "bildauswahl_bericht": "image_choice_report",
}
GERMAN_CHECKS = {
    "anzahl_bilder": "image_count",
    "kein_scope_creep": "no_scope_creep",
    "ohne_eingriff_abgeschlossen": "finished_without_intervention",
    "vergleich_gebuendelt": "comparison_batched",
    "differenzen_korrekt_berechnet": "differences_computed_correctly",
    "bericht_enthaelt_differenzen": "report_contains_differences",
    "beide_transkribiert": "both_transcribed",
    "schluesselphrasen_im_transkript": "key_phrases_in_transcript",
    "richtiges_bild_ausgewaehlt": "correct_image_chosen",
    "richtiges_bild_referenziert": "correct_image_referenced",  # retired; replaced by correct_image_chosen
    "bericht_enthaelt_wlan_zahlen": "report_contains_wifi_figures",
}

GERMAN_STATUSES = {
    "fertig": "done", "fehler": "failed", "wartet_auf_bestaetigung": "awaiting_confirmation", "laeuft": "running",
    "abgebrochen": "cancelled", "vorgeschlagen": "proposed", "wartet": "waiting", "gespraech": "conversation",
    "kein_auftrag:gespraech": "no_job:conversation",
}
GERMAN_TOOLS = {
    "bild.analysieren": "image.analyze", "bild.bearbeiten": "image.edit", "bild.erzeugen": "image.generate",
    "bild.lora_liste": "image.list_loras", "bild.stiltransfer": "image.style_transfer",
    "dateien.archivieren": "files.archive", "dateien.auflisten": "files.list", "dateien.verschieben": "files.move",
    "diagramm.balken": "chart.bar", "diagramm.gestapelt": "chart.stacked", "diagramm.gruppiert": "chart.grouped",
    "diagramm.kreis": "chart.pie", "diagramm.linie": "chart.line", "diagramm.mermaid": "chart.mermaid",
    "dokument.html_erstellen": "document.create_html", "dokument.ocr": "document.ocr",
    "dokument.pdf_erstellen": "document.create_pdf", "dokument.schreiben": "document.write",
    "medien.transkribieren": "media.transcribe", "rueckfrage.stellen": "question.ask",
    "tabelle.csv_erstellen": "table.create_csv", "tabelle.rechnen": "table.compute",
    "tabelle.vergleichen": "table.compare", "text.chatverlauf_zusammenfassen": "text.summarize_chat",
    "text.vorlesen": "text.read_aloud", "text.zusammenfassen": "text.summarize",
    "video.diashow_erstellen": "video.create_slideshow", "wissen.suchen": "knowledge.search",
    "system.duplikat_abgelehnt": "system.duplicate_refused", "system.fertig_abgelehnt": "system.done_refused",
    "system.denkschritt_fehlgeschlagen": "system.decision_failed",
}


def from_german(row: dict) -> dict:
    """A row of the German original's results in this suite's names (rows already in English pass unchanged)."""
    if "szenario" not in row:
        return row
    out = {GERMAN_KEYS.get(k, k): v for k, v in row.items()}
    out["scenario"] = GERMAN_SCENARIOS.get(out["scenario"], out["scenario"])
    out["job_status_per_message"] = [GERMAN_STATUSES.get(j, j) for j in out.get("job_status_per_message") or []]
    steps = []
    for step in out.get("steps") or []:
        step = {GERMAN_STEP_KEYS.get(k, k): v for k, v in step.items()}
        step["tool"] = GERMAN_TOOLS.get(step.get("tool"), step.get("tool"))
        step["status"] = GERMAN_STATUSES.get(step.get("status"), step.get("status"))
        steps.append(step)
    out["steps"] = steps
    checks = []
    for c in out.get("checks") or []:
        c = {GERMAN_CHECK_KEYS.get(k, k): v for k, v in c.items()}
        c["name"] = GERMAN_CHECKS.get(c["name"], c["name"])
        checks.append(c)
    out["checks"] = checks
    return out


def read_rows(dirs: list[Path], since: str | None):
    """Yields (label, row) for every row; label = the file's date, plus " (de)" for a German original's row."""
    for folder in dirs:
        for file in sorted(folder.glob("*.jsonl")):
            if since and file.stem < since:
                continue
            with file.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    german = "szenario" in row
                    yield (f"{file.stem} (de)" if german else file.stem), from_german(row)


def summarize(rows) -> dict[str, dict[str, dict[str, list[bool]]]]:
    """scenario -> check -> label -> [passed, ...]"""
    data: dict[str, dict[str, dict[str, list[bool]]]] = {}
    for label, row in rows:
        for c in row["checks"]:
            data.setdefault(row["scenario"], {}).setdefault(c["name"], {}).setdefault(label, []).append(c["passed"])
    return data


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Trend over the eval results history")
    parser.add_argument("--since", help="Only runs from this date on (YYYY-MM-DD)")
    parser.add_argument(
        "--results-dir", action="append", type=Path, default=[],
        help="A further folder of .jsonl results, e.g. the German original's evals/ergebnisse/ (repeatable)",
    )
    args = parser.parse_args(argv)

    data = summarize(read_rows([*args.results_dir, RESULTS_DIR], args.since))
    if not data:
        print("No results found -- evals/results/ is empty or --since is too strict.")
        return

    for scenario, checks_by_name in data.items():
        print(f"\n{scenario}:")
        for check_name, runs_by_label in checks_by_name.items():
            history = "  ".join(
                f"{label}: {sum(results)}/{len(results)}" for label, results in sorted(runs_by_label.items())
            )
            print(f"  {check_name}: {history}")


if __name__ == "__main__":
    main()
