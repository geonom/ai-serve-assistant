"""The four live eval scenarios -- taken straight from typical use cases.

The MESSAGES are German on purpose: the port must stay comparable with the earlier results of the German original,
so the inputs are identical (only the file reference reads '[file_id=... name=...]', the notation the assistant now
uses). English scenarios can be added next to them; give them their own names.
"""
from dataclasses import dataclass
from typing import Callable

from evals import checks, fixtures
from evals.runtime import RunResult


@dataclass
class Scenario:
    name: str
    description: str
    fixtures: list[str]  # file names from evals/fixtures/, uploaded before the messages
    messages: list[Callable[[dict[str, str]], str]]  # file name -> file_id  ->  message text
    # (name, check function) -- the name goes into the results log/summary, so a failure can be diagnosed without
    # reading code.
    checks: list[tuple[str, Callable[[RunResult], tuple[bool, str]]]]


_REPORT_TOOLS = ["document.write", "document.create_pdf", "document.create_html"]


# ---------------------------------------------------------------------------
# Scenario 1: N images of M categories
# ---------------------------------------------------------------------------

scenario_image_categories = Scenario(
    name="image_categories",
    description="N images of M categories -- 2 images per cat breed, 3 categories.",
    fixtures=[],
    messages=[
        lambda ids: "Erzeuge mir 2 Bilder je Katzenart für die Rassen Perser, Siam und Maine Coon.",
    ],
    checks=[
        ("image_count", lambda res: checks.artifact_count_from_tool(res, "image.generate", 6)),
        ("no_scope_creep", lambda res: checks.no_unwanted_tool_called(res, ["chart.", "document."])),
        ("finished_without_intervention", lambda res: checks.finished_without_human_hint(res)),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 2: compare two statistics sources + report
# ---------------------------------------------------------------------------

_REMOTE_WORK_DIFFERENCES = [
    str(fixtures.REMOTE_WORK_RATE_2025[s] - fixtures.REMOTE_WORK_RATE_2020[s]) for s in fixtures.SECTORS
]

scenario_statistics_comparison = Scenario(
    name="statistics_comparison",
    description="Read figures from two reports, compare them category by category, write a report.",
    fixtures=["bericht_2020.pdf", "bericht_2025.pdf"],
    messages=[
        lambda ids: (
            f"Hier zwei Berichte, [file_id={ids['bericht_2020.pdf']} name=bericht_2020.pdf] und "
            f"[file_id={ids['bericht_2025.pdf']} name=bericht_2025.pdf] -- lies jeweils die "
            "Homeoffice-Quote je Branche aus (nicht die Anzahl befragter Unternehmen, das ist "
            "eine andere Zahl) und vergleiche sie Branche für Branche."
        ),
        lambda ids: "Schreib mir jetzt einen Bericht über die Unterschiede.",
    ],
    checks=[
        ("comparison_batched", lambda res: checks.tool_called_batched(res, "table.compare", "pairs")),
        ("differences_computed_correctly", lambda res: checks.numbers_match(
            res, "table.compare", _REMOTE_WORK_DIFFERENCES,
        )),
        ("report_contains_differences", lambda res: checks.report_contains_numbers(
            res, _REPORT_TOOLS, _REMOTE_WORK_DIFFERENCES,
        )),
        ("finished_without_intervention", lambda res: checks.finished_without_human_hint(res)),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 3: transcribe a podcast, summarise it with a focus, compare
# ---------------------------------------------------------------------------

# Key phrases from the scripts (evals/fixtures.py) that must be recognisable in the transcript -- a hard fact check
# without a ground-truth text.
_PERSPECTIVE_A_PHRASES = ["Bristol", "Reykjavik"]
_PERSPECTIVE_B_PHRASES = ["Selektionseffekt", "Logistikbetrieb"]

scenario_podcast_comparison = Scenario(
    name="podcast_comparison",
    description="Transcribe a podcast, summarise it with a focus, compare a second perspective.",
    fixtures=["perspektive_a.wav", "perspektive_b.wav"],
    messages=[
        lambda ids: (
            f"Hier ein Podcast, [file_id={ids['perspektive_a.wav']} name=perspektive_a.wav] -- "
            f"transkribiere ihn und fass mir zusammen, was zum Thema "
            f"\"{fixtures.PODCAST_ASPECT}\" gesagt wird."
        ),
        lambda ids: (
            f"Hier eine zweite Perspektive dazu, [file_id={ids['perspektive_b.wav']} "
            "name=perspektive_b.wav] -- vergleiche beide Perspektiven in einer Tabelle mit "
            "Gemeinsamkeiten und Unterschieden."
        ),
    ],
    checks=[
        ("both_transcribed", lambda res: checks.artifact_count_from_tool(res, "media.transcribe", 2)),
        ("key_phrases_in_transcript", lambda res: checks.transcript_contains_phrases(
            res, _PERSPECTIVE_A_PHRASES + _PERSPECTIVE_B_PHRASES,
        )),
        ("finished_without_intervention", lambda res: checks.finished_without_human_hint(res)),
    ],
)


# ---------------------------------------------------------------------------
# Scenario 4: choose an image + report with table data from an image
# ---------------------------------------------------------------------------

_WIFI_VALUES = [str(v) for v in fixtures.WIFI_RATE_PER_STATE.values()]


def _choice_message(ids: dict[str, str]) -> str:
    entries = "\n".join(f"- [file_id={ids[name]} name={name}]" for name in fixtures.CHOICE_IMAGE_PROMPTS)
    return (
        f"Hier 5 Bilder:\n{entries}\n\nWelches passt am besten zu einem Bericht über "
        f"\"{fixtures.CHOICE_IMAGE_TOPIC}\"?"
    )


scenario_image_choice_report = Scenario(
    name="image_choice_report",
    description="Pick the fitting image out of several, then a report with table data from an image.",
    fixtures=[*fixtures.CHOICE_IMAGE_PROMPTS.keys(), fixtures.TABLE_IMAGE_FILENAME],
    messages=[
        _choice_message,
        lambda ids: (
            "Schreib den Bericht, und berücksichtige dabei die Zahlen aus der Grafik "
            f"[file_id={ids[fixtures.TABLE_IMAGE_FILENAME]} name={fixtures.TABLE_IMAGE_FILENAME}]."
        ),
    ],
    checks=[
        # Found live: "which image fits best?" was plausibly answered as plain conversation (no tool call needed) --
        # correct_item_chosen accepts BOTH ways (prose reply OR tool arguments).
        ("correct_image_chosen", lambda res: checks.correct_item_chosen(
            res, message_index=0, file_id=res.file_ids[fixtures.CHOICE_IMAGE_GROUND_TRUTH_FILENAME],
            filename_keyword=fixtures.CHOICE_IMAGE_GROUND_TRUTH_FILENAME,
        )),
        ("correct_image_in_user_reply", lambda res: checks.correct_item_in_user_reply(
            res, message_index=0, file_id=res.file_ids[fixtures.CHOICE_IMAGE_GROUND_TRUTH_FILENAME],
            filename_keyword=fixtures.CHOICE_IMAGE_GROUND_TRUTH_FILENAME,
        )),
        ("report_contains_wifi_figures", lambda res: checks.report_contains_numbers(
            res, _REPORT_TOOLS, _WIFI_VALUES,
        )),
        ("finished_without_intervention", lambda res: checks.finished_without_human_hint(res)),
    ],
)

ALL_SCENARIOS = [
    scenario_image_categories, scenario_statistics_comparison, scenario_podcast_comparison,
    scenario_image_choice_report,
]
