"""Fixture generation for the live eval suite (evals/).

Creates test material with KNOWN ground truth once -- cached in evals/fixtures/ and only read afterwards (nothing is
regenerated on each run; a file that already exists is never overwritten, so the committed PDFs/PNGs stay
byte-identical to the ones earlier results were measured with).

The fixtures are deliberately RICH ("ecological validity"): multi-page documents with real running text and a
distractor table instead of a bare list of numbers, podcast scripts several minutes long instead of one-sentence
facts, real photos generated through the image tool instead of placeholder areas. A model that reads an isolated
table without trouble says little about real use.

The CONTENT (report texts, table labels, podcast scripts, image prompts) is German on purpose: the scenarios must stay
comparable with the earlier German results (identical inputs). Don't translate it; add English fixtures next to it
instead.
"""
import io
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# ---------------------------------------------------------------------------
# Scenario 2: statistics comparison -- two multi-page "reports" (2020/2025) with real running text, ONE ground-truth
# table (remote-work rate per sector) and ONE thematically plausible but irrelevant distractor table (number of
# companies surveyed per sector -- it shares the row labels with the ground-truth table, so the model really has to
# find the right COLUMN/table, not just copy any number next to "Verwaltung").
# ---------------------------------------------------------------------------

SECTORS = ["Verwaltung", "Bildung", "Gesundheitswesen", "Industrie & Produktion", "IT & Software"]

# Ground truth: remote-work rate in percent per sector and year.
REMOTE_WORK_RATE_2020 = {
    "Verwaltung": 35, "Bildung": 12, "Gesundheitswesen": 5,
    "Industrie & Produktion": 8, "IT & Software": 45,
}
REMOTE_WORK_RATE_2025 = {
    "Verwaltung": 48, "Bildung": 22, "Gesundheitswesen": 9,
    "Industrie & Produktion": 11, "IT & Software": 68,
}
# Distractor: number of companies surveyed per sector (different magnitude/meaning than the remote-work rate, but the
# same row labels).
COMPANIES_SURVEYED_2020 = {
    "Verwaltung": 210, "Bildung": 156, "Gesundheitswesen": 98,
    "Industrie & Produktion": 187, "IT & Software": 191,
}
COMPANIES_SURVEYED_2025 = {
    "Verwaltung": 224, "Bildung": 178, "Gesundheitswesen": 112,
    "Industrie & Produktion": 201, "IT & Software": 200,
}
# Second, purely methodological distractor: sample composition by company size (sums to the whole sample per year).
SIZE_CLASSES_2020 = {"Klein (<50 Beschäftigte)": 412, "Mittel (50-249)": 301, "Groß (250+)": 129}
SIZE_CLASSES_2025 = {"Klein (<50 Beschäftigte)": 445, "Mittel (50-249)": 328, "Groß (250+)": 142}

_BACKGROUND_2020 = (
    "Der Wandel der Arbeitswelt hin zu flexibleren Arbeitsformen wird seit Jahren diskutiert, "
    "doch bis zum Beginn des Jahrzehnts blieb die tatsächliche Verbreitung von "
    "Homeoffice-Arbeitsplätzen in den meisten deutschen Unternehmen vergleichsweise gering. "
    "Insbesondere kleinere und mittlere Betriebe zeigten sich häufig zurückhaltend, sei es aus "
    "organisatorischen Bedenken, aus Sorge vor Kontrollverlust oder schlicht aus Mangel an "
    "geeigneter technischer Infrastruktur. Gleichzeitig mehrten sich in den Jahren vor der "
    "vorliegenden Erhebung Stimmen aus Wissenschaft und Wirtschaftsverbänden, die eine "
    "systematischere, branchenübergreifende Datengrundlage forderten, um fundierte Aussagen "
    "über den tatsächlichen Status quo treffen zu können, statt sich auf Einzelfallberichte "
    "oder anekdotische Evidenz zu verlassen. Der vorliegende Bericht des Instituts für "
    "Arbeitsmarktforschung (IfAF) will genau diese Lücke schließen und erstmals eine "
    "vergleichbare, methodisch einheitliche Erhebung über mehrere Wirtschaftszweige hinweg "
    "vorlegen, die in den Folgejahren wiederholt werden soll, um Entwicklungen im Zeitverlauf "
    "sichtbar zu machen.\n\n"
    "International zeigte sich zu diesem Zeitpunkt bereits ein uneinheitliches Bild: Während "
    "einzelne skandinavische Länder in Befragungen des europäischen Statistikamts bereits "
    "deutlich höhere Homeoffice-Anteile auswiesen als der mitteleuropäische Durchschnitt, "
    "lagen südeuropäische Länder tendenziell darunter, was unter anderem mit Unterschieden in "
    "der Wirtschaftsstruktur, der Verbreitung kleiner Familienbetriebe sowie kulturellen "
    "Vorstellungen von Präsenz und Führung erklärt wurde. Ein direkter Vergleich zwischen "
    "Ländern ist jedoch nur eingeschränkt aussagekräftig, da die zugrundeliegenden "
    "Erhebungsmethoden und Definitionen von Homeoffice sich teils erheblich unterscheiden. Der "
    "vorliegende Bericht beschränkt sich daher bewusst auf eine in sich konsistente, national "
    "einheitliche Erhebung und verzichtet auf einen direkten internationalen Vergleich."
)
_REGIONAL_OBSERVATIONS_2020 = (
    "Neben der branchenbezogenen Auswertung liefert die Erhebung auch erste Hinweise auf "
    "regionale Unterschiede, auch wenn diese aufgrund der begrenzten Stichprobengröße je "
    "Bundesland nicht im Detail ausgewiesen werden können. Auffällig war insbesondere, dass "
    "Unternehmen mit Hauptsitz in Ballungsräumen tendenziell höhere Homeoffice-Quoten meldeten "
    "als vergleichbare Betriebe in ländlich geprägten Regionen, was sich unter anderem mit "
    "längeren durchschnittlichen Pendelstrecken in Großstadtregionen sowie einer im Schnitt "
    "besseren digitalen Infrastruktur erklären lässt. Auch das Alter der Belegschaft schien "
    "eine Rolle zu spielen: In Unternehmen mit einem im Branchenvergleich jüngeren "
    "Personalstamm lag die gemeldete Homeoffice-Quote im Mittel höher als in Unternehmen mit "
    "einer älteren Altersstruktur, wobei hier weitere Forschung nötig wäre, um zwischen einem "
    "reinen Alterseffekt und branchenspezifischen Besonderheiten sauber zu unterscheiden. Diese "
    "Beobachtungen sind als vorläufig zu betrachten und sollen in einer künftigen, gezielt "
    "regional geschichteten Stichprobe vertieft untersucht werden."
)

_INTRODUCTION_2020 = (
    "Der vorliegende Bericht fasst die Ergebnisse einer branchenübergreifenden "
    "Befragung zur Nutzung von Homeoffice-Arbeitsplätzen in Deutschland zusammen, "
    "durchgeführt im Auftrag des Instituts für Arbeitsmarktforschung (IfAF) im "
    "Zeitraum von März bis Mai 2020. Ziel der Erhebung war es, ein belastbares "
    "Bild davon zu gewinnen, in welchem Umfang Beschäftigte verschiedener "
    "Wirtschaftszweige zum Zeitpunkt der Befragung zumindest teilweise von "
    "zuhause aus arbeiteten. Die Ergebnisse dienen als Ausgangspunkt für "
    "spätere Vergleichserhebungen und sollen Unternehmen sowie politischen "
    "Entscheidungsträgern eine Orientierung für Investitionen in digitale "
    "Infrastruktur bieten."
)
_METHOD_2020 = (
    "An der Befragung nahmen insgesamt 842 Unternehmen aus fünf ausgewählten "
    "Branchen teil: Verwaltung, Bildung, Gesundheitswesen, Industrie und "
    "Produktion sowie Informationstechnologie und Software. Die Teilnahme "
    "erfolgte freiwillig über einen webbasierten Fragebogen, der über "
    "Branchenverbände verteilt wurde. Als Homeoffice-Quote wird in dieser "
    "Erhebung der Anteil der Beschäftigten definiert, die im Befragungszeitraum "
    "an mindestens einem Arbeitstag pro Woche außerhalb der betrieblichen "
    "Arbeitsstätte¹ tätig waren. Die Angaben beruhen auf Selbstauskünften der "
    "teilnehmenden Unternehmen und wurden nicht extern verifiziert.\n\n"
    "Der Fragebogen umfasste insgesamt 24 Fragen zu Arbeitsorganisation, "
    "technischer Ausstattung und der subjektiven Einschätzung der Führungsebene "
    "gegenüber Homeoffice-Regelungen, wovon für den vorliegenden Bericht "
    "ausschließlich die quantitativen Angaben zur tatsächlichen Homeoffice-Quote "
    "ausgewertet wurden. Die Rücklaufquote lag bei rund 34 Prozent der "
    "angeschriebenen Unternehmen, was für webbasierte Unternehmensbefragungen im "
    "branchenüblichen Rahmen liegt. Eine Gewichtung nach Unternehmensgröße wurde "
    "nicht vorgenommen, sodass insbesondere die Angaben größerer Unternehmen mit "
    "mehreren Hundert Beschäftigten das Gesamtbild stärker beeinflussen als die "
    "zahlreicher, aber im Antwortverhalten unterrepräsentierter Kleinstunternehmen."
)
_DISCUSSION_2020 = (
    "Die Ergebnisse zeigen ein deutliches Gefälle zwischen den untersuchten "
    "Branchen: Während im Bereich IT & Software bereits 2020 knapp die Hälfte "
    "der Beschäftigten zumindest zeitweise im Homeoffice arbeitete, lag der "
    "Anteil im Gesundheitswesen mit 5 Prozent erwartungsgemäß am niedrigsten -- "
    "vermutlich bedingt durch die Präsenzpflicht in der unmittelbaren "
    "Patientenversorgung. Auch in der Industrie und Produktion blieb Homeoffice "
    "mit 8 Prozent die Ausnahme, was sich durch die Bindung vieler Tätigkeiten "
    "an Maschinen und Betriebsstätten erklären lässt. Verwaltung und Bildung "
    "liegen mit 35 bzw. 12 Prozent im Mittelfeld.\n\n"
    "Bemerkenswert ist außerdem die Spannweite innerhalb der Branche IT & "
    "Software selbst: Gespräche mit einzelnen teilnehmenden Unternehmen "
    "deuteten darauf hin, dass insbesondere Unternehmen mit einem hohen Anteil "
    "an Entwicklungstätigkeiten deutlich höhere Homeoffice-Quoten meldeten als "
    "solche mit einem größeren Anteil an Vertriebs- oder Kundensupport-Personal, "
    "das häufiger auf telefonische oder persönliche Erreichbarkeit an einem "
    "festen Standort angewiesen ist. Eine branchenintern differenziertere "
    "Auswertung nach Tätigkeitsprofil war im Rahmen dieser Erhebung nicht "
    "möglich, wäre aber für künftige Wellen wünschenswert.\n\n"
    "Einschränkend ist zu erwähnen, dass die Stichprobe nicht als repräsentativ "
    "für alle Unternehmen der jeweiligen Branche gelten kann, da die Teilnahme "
    "freiwillig erfolgte und größere, digital bereits gut aufgestellte "
    "Unternehmen möglicherweise überproportional vertreten sind. Eine "
    "Wiederholung der Erhebung in den Folgejahren ist vorgesehen.\n\n"
    "Für die Interpretation der vorliegenden Zahlen ist außerdem zu berücksichtigen, dass der "
    "Erhebungszeitraum, März bis Mai 2020, in eine Phase besonderer wirtschaftlicher "
    "Unsicherheit fiel. Einzelne der befragten Unternehmen wiesen in den offenen "
    "Freitextfeldern des Fragebogens darauf hin, dass kurzfristige betriebliche Anpassungen im "
    "Erhebungszeitraum stattgefunden hatten, deren längerfristige Stabilität zum "
    "Befragungszeitpunkt selbst noch nicht abschließend beurteilt werden konnte. Die "
    "vorliegenden Werte sind insofern als Momentaufnahme zu verstehen und nicht zwangsläufig "
    "als Abbild eines bereits verfestigten, dauerhaften Zustands."
)

_BACKGROUND_2025 = (
    "Seit der ersten Erhebung des Instituts für Arbeitsmarktforschung (IfAF) im Jahr 2020 hat "
    "sich die Diskussion um flexible Arbeitsformen spürbar verschoben: Was damals noch vielfach "
    "als vorübergehende Ausnahmeregelung galt, wird inzwischen in vielen Unternehmen als "
    "dauerhafter Bestandteil der Arbeitsorganisation verstanden. Gleichzeitig mehren sich seit "
    "einiger Zeit auch kritische Stimmen, die vor einer schleichenden Erosion der "
    "Unternehmenskultur oder vor Nachteilen für den informellen Wissensaustausch warnen, wenn "
    "Präsenz im Büro dauerhaft zur Ausnahme wird. Vor diesem Hintergrund erschien es dem IfAF "
    "besonders wichtig, die Ausgangserhebung mit identischer Methodik zu wiederholen, um "
    "belastbare Aussagen über die tatsächliche Entwicklung treffen zu können, statt sich auf "
    "die in der öffentlichen Debatte kursierenden, oft widersprüchlichen Einzelmeinungen zu "
    "verlassen.\n\n"
    "Hinzu kommt, dass sich in den vergangenen fünf Jahren auch die technischen "
    "Rahmenbedingungen spürbar verändert haben: Videokonferenzsysteme, kollaborative "
    "Arbeitswerkzeuge und cloudbasierte Dokumentenverwaltung haben in nahezu allen Branchen "
    "eine deutlich größere Reife und Verbreitung erreicht als noch zu Beginn des Jahrzehnts, "
    "was die praktische Umsetzung von Homeoffice-Regelungen in vielen Unternehmen erheblich "
    "erleichtert haben dürfte. Gleichzeitig berichten einzelne Branchenverbände von einer "
    "gegenläufigen Entwicklung in bestimmten Teilbereichen, insbesondere in Unternehmen mit "
    "stark hierarchisch geprägter Führungskultur, in denen es in den letzten beiden Jahren "
    "vereinzelt zu einer teilweisen Rücknahme bestehender Homeoffice-Regelungen gekommen sein "
    "soll. Ob sich ein solcher Trend auch in den quantitativen Daten der vorliegenden Erhebung "
    "niederschlägt, wird im Ergebnisteil genauer betrachtet."
)
_INTRODUCTION_2025 = (
    "Fünf Jahre nach der ersten branchenübergreifenden Erhebung zur "
    "Homeoffice-Nutzung legt das Institut für Arbeitsmarktforschung (IfAF) eine "
    "Folgestudie vor, die dieselbe Methodik anwendet, um Entwicklungen im "
    "Zeitverlauf sichtbar zu machen. Die Befragung wurde erneut zwischen März "
    "und Mai, diesmal im Jahr 2025, durchgeführt und richtete sich an dieselben "
    "fünf Wirtschaftszweige wie in der Ausgangserhebung: Verwaltung, Bildung, "
    "Gesundheitswesen, Industrie und Produktion sowie Informationstechnologie "
    "und Software."
)
_METHOD_2025 = (
    "An der aktuellen Befragung beteiligten sich 915 Unternehmen. Die "
    "Definition der Homeoffice-Quote wurde unverändert aus der Erhebung 2020 "
    "übernommen: als Homeoffice gilt weiterhin mindestens ein Arbeitstag pro "
    "Woche außerhalb der betrieblichen Arbeitsstätte¹. Wie bereits 2020 beruhen "
    "die Angaben auf freiwilligen Selbstauskünften der teilnehmenden "
    "Unternehmen und wurden nicht extern verifiziert.\n\n"
    "Der Fragebogen wurde bewusst unverändert aus der Erhebung 2020 übernommen, "
    "um die Vergleichbarkeit der beiden Wellen nicht durch methodische "
    "Anpassungen zu gefährden. Die Rücklaufquote lag mit rund 31 Prozent leicht "
    "unter dem Wert der Ausgangserhebung, was teilweise mit einer allgemein "
    "gestiegenen Zurückhaltung gegenüber Unternehmensbefragungen erklärt werden "
    "kann. Auch in dieser Welle wurde auf eine Gewichtung nach Unternehmensgröße "
    "verzichtet, um die Vergleichbarkeit mit der Erhebung 2020 zu wahren."
)
_REGIONAL_OBSERVATIONS_2025 = (
    "Die 2020 beobachteten regionalen Unterschiede zwischen Ballungsräumen und ländlichen "
    "Regionen bestehen in der aktuellen Erhebung grundsätzlich fort, haben sich der Tendenz "
    "nach aber etwas verringert. Eine mögliche Erklärung ist der in den vergangenen Jahren "
    "spürbar verbesserte Breitbandausbau auch in ländlicheren Gebieten, wodurch die technische "
    "Infrastruktur als limitierender Faktor an Bedeutung verloren haben könnte. Auch der "
    "2020 beobachtete Zusammenhang zwischen dem Alter der Belegschaft und der "
    "Homeoffice-Quote fällt in der aktuellen Erhebung schwächer aus, was darauf hindeuten "
    "könnte, dass sich Homeoffice mittlerweile über nahezu alle Altersgruppen hinweg als "
    "akzeptierte Arbeitsform etabliert hat. Belastbare, statistisch abgesicherte Aussagen "
    "erlaubt die vorliegende Stichprobengröße für diese Teilfragen jedoch weiterhin nicht."
)
_DISCUSSION_2025 = (
    "Im Vergleich zur Erhebung 2020 zeigt sich in allen fünf Branchen ein "
    "Anstieg der Homeoffice-Quote, wenngleich in unterschiedlichem Ausmaß. "
    "Besonders deutlich fiel der Zuwachs im Bereich IT & Software aus, wo "
    "mittlerweile mehr als zwei Drittel der Beschäftigten zumindest zeitweise "
    "von zuhause arbeiten. Auch im Gesundheitswesen und in der Industrie und "
    "Produktion ist trotz weiterhin vergleichsweise niedriger Ausgangswerte "
    "eine Zunahme erkennbar, was auf eine zunehmende Verbreitung hybrider "
    "Arbeitsmodelle auch in präsenzintensiven Branchen hindeutet.\n\n"
    "Auffällig ist, dass sich der relative Abstand zwischen den Branchen kaum "
    "verändert hat -- die Rangfolge von IT & Software über Verwaltung und "
    "Bildung bis hin zu Industrie und Gesundheitswesen ist über beide "
    "Erhebungswellen hinweg stabil geblieben, auch wenn das absolute Niveau in "
    "allen Branchen gestiegen ist. Das deutet darauf hin, dass strukturelle "
    "Merkmale der jeweiligen Tätigkeiten, etwa der Anteil an Bildschirmarbeit "
    "gegenüber Präsenzpflicht am Arbeitsort, über die Zeit hinweg ein stabilerer "
    "Faktor für die Homeoffice-Quote sind als etwa kurzfristige "
    "Konjunkturentwicklungen oder einzelne Unternehmensentscheidungen.\n\n"
    "Wie bereits in der Erhebung 2020 ist auch dieses Ergebnis aufgrund der "
    "freiwilligen Teilnahme nicht uneingeschränkt repräsentativ. Ein direkter "
    "Vergleich zur Vorerhebung ist dennoch aufschlussreich, da Methodik und "
    "Fragebogen unverändert blieben.\n\n"
    "Für die nächste Erhebungswelle, die für das Jahr 2030 geplant ist, empfiehlt das IfAF "
    "eine methodische Erweiterung um eine Gewichtung nach Unternehmensgröße sowie eine "
    "regional geschichtete Stichprobenziehung, um die in beiden bisherigen Wellen "
    "beobachteten, aber statistisch nicht ausreichend abgesicherten regionalen Unterschiede "
    "belastbarer auswerten zu können. Auch eine Erweiterung um zusätzliche Branchen, "
    "insbesondere den Einzelhandel und die Logistik, wird derzeit innerhalb des Instituts "
    "diskutiert, wurde für die vorliegende Erhebung aber aus Gründen der Vergleichbarkeit mit "
    "der Ausgangserhebung 2020 bewusst zurückgestellt."
)
_FOOTNOTE = "¹ Als betriebliche Arbeitsstätte gilt der vertraglich festgelegte Hauptarbeitsort der/des Beschäftigten."


def _text_page(fig_title: str, paragraphs: list[str]) -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = fig.add_axes((0.1, 0.08, 0.8, 0.84))
    ax.axis("off")
    ax.text(0, 1.0, fig_title, fontsize=16, weight="bold", va="top", ha="left", wrap=True)
    y = 0.9
    for paragraph in paragraphs:
        wrapped = "\n".join(textwrap.wrap(paragraph, width=78))
        ax.text(0, y, wrapped, fontsize=11, va="top", ha="left", wrap=True, linespacing=1.5)
        y -= 0.06 + 0.022 * (wrapped.count("\n") + 1)
    return fig


def _table_page(title: str, table1_title: str, table1: dict, column1: str,
                table2_title: str, table2: dict, column2: str) -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(title, fontsize=14, weight="bold", y=0.97)

    ax1 = fig.add_axes((0.1, 0.55, 0.8, 0.35))
    ax1.axis("off")
    ax1.set_title(table1_title, fontsize=12, loc="left")
    rows1 = [[s, str(table1[s])] for s in SECTORS]
    t1 = ax1.table(cellText=rows1, colLabels=["Branche", column1], loc="center", cellLoc="left")
    t1.auto_set_font_size(False)
    t1.set_fontsize(10)
    t1.scale(1, 1.6)

    ax2 = fig.add_axes((0.1, 0.08, 0.8, 0.35))
    ax2.axis("off")
    ax2.set_title(table2_title, fontsize=12, loc="left")
    rows2 = [[s, str(table2[s])] for s in SECTORS]
    t2 = ax2.table(cellText=rows2, colLabels=["Branche", column2], loc="center", cellLoc="left")
    t2.auto_set_font_size(False)
    t2.set_fontsize(10)
    t2.scale(1, 1.6)
    return fig


def _small_table_page(title: str, table_title: str, table: dict, column: str) -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(title, fontsize=14, weight="bold", y=0.97)
    ax = fig.add_axes((0.1, 0.65, 0.8, 0.22))
    ax.axis("off")
    ax.set_title(table_title, fontsize=12, loc="left")
    rows = [[k, str(v)] for k, v in table.items()]
    t = ax.table(cellText=rows, colLabels=["Größenklasse", column], loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.6)
    return fig


def _create_statistics_pdf(
    filename: str, title: str, background: str, introduction: str, method: str,
    rate: dict, companies: dict, size_classes: dict, regional_observations: str,
    discussion: str,
) -> Path:
    path = FIXTURES_DIR / filename
    if path.exists():
        return path
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        pdf.savefig(_text_page(title, [background]))
        pdf.savefig(_text_page("Einleitung und Methodik", [introduction, method]))
        pdf.savefig(_table_page(
            "Ergebnisse", "Homeoffice-Quote je Branche (%)", rate, "Quote (%)",
            "Anzahl befragter Unternehmen je Branche", companies, "Anzahl",
        ))
        fig_small = _small_table_page(
            "Stichprobe und regionale Beobachtungen",
            "Stichprobenzusammensetzung nach Unternehmensgröße", size_classes, "Anzahl",
        )
        ax_text = fig_small.add_axes((0.1, 0.08, 0.8, 0.5))
        ax_text.axis("off")
        wrapped = "\n".join(textwrap.wrap(regional_observations, width=78))
        ax_text.text(0, 1.0, wrapped, fontsize=11, va="top", ha="left", wrap=True, linespacing=1.5)
        pdf.savefig(fig_small)
        pdf.savefig(_text_page("Diskussion und Fazit", [discussion, _FOOTNOTE]))
    path.write_bytes(buffer.getvalue())
    return path


def create_statistics_pdfs() -> tuple[Path, Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    path_2020 = _create_statistics_pdf(
        "bericht_2020.pdf", "Bericht zur Homeoffice-Nutzung nach Branche -- Erhebung 2020",
        _BACKGROUND_2020, _INTRODUCTION_2020, _METHOD_2020, REMOTE_WORK_RATE_2020,
        COMPANIES_SURVEYED_2020, SIZE_CLASSES_2020, _REGIONAL_OBSERVATIONS_2020,
        _DISCUSSION_2020,
    )
    path_2025 = _create_statistics_pdf(
        "bericht_2025.pdf", "Bericht zur Homeoffice-Nutzung nach Branche -- Erhebung 2025",
        _BACKGROUND_2025, _INTRODUCTION_2025, _METHOD_2025, REMOTE_WORK_RATE_2025,
        COMPANIES_SURVEYED_2025, SIZE_CLASSES_2025, _REGIONAL_OBSERVATIONS_2025,
        _DISCUSSION_2025,
    )
    return path_2020, path_2025


# ---------------------------------------------------------------------------
# Scenario 3: podcast -- two natural scripts several minutes long (perspective A/B on the same topic, the four-day
# week). Deliberately NOT a fact telegram: the target aspect ("Auswirkungen auf die Produktivität") sits embedded in
# the middle of both clips, surrounded by introduction, examples, digression and conclusion -- summarising here really
# means selecting, not repeating.
# ---------------------------------------------------------------------------

PODCAST_ASPECT = "Auswirkungen auf die Produktivität"

PODCAST_SCRIPT_PERSPECTIVE_A = (
    "Hallo und herzlich willkommen zurück zu unserem Podcast über neue Arbeitsmodelle. Heute geht es "
    "um ein Thema, das gerade in aller Munde ist: die Vier-Tage-Woche. Ich beschäftige mich jetzt "
    "seit über drei Jahren mit diesem Thema, habe mit Dutzenden Unternehmen gesprochen, die das "
    "ausprobiert haben, war bei zwei Konferenzen dazu als Zuhörerin dabei, und ich muss ehrlich "
    "sagen, meine anfängliche Skepsis ist mittlerweile einer echten Begeisterung gewichen. Deswegen "
    "freue ich mich richtig, dass wir heute mal eine ganze Folge Zeit haben, um tiefer einzusteigen, "
    "statt das Thema nur am Rande zu streifen, wie wir es in der Vergangenheit schon ein paar Mal "
    "gemacht haben.\n\n"
    "Fangen wir mal ganz von vorne an, damit alle, die neu dazugestoßen sind, auch mitkommen. Die "
    "Idee der Vier-Tage-Woche ist ja eigentlich gar nicht so neu, wie viele denken. Es gab schon in "
    "den Siebzigerjahren erste Experimente dazu, unter anderem in einigen skandinavischen Fabriken, "
    "die mit verkürzten Schichten experimentiert haben, um die Fluktuation zu senken. Damals ist "
    "davon aber wenig hängen geblieben, das Thema ist über Jahrzehnte fast komplett von der "
    "Bildfläche verschwunden. Richtig Fahrt aufgenommen hat die Debatte erst in den letzten Jahren, "
    "und da muss man, glaube ich, vor allem drei große Ereignisse nennen. Da wäre zum einen der "
    "isländische Großversuch, der zwischen 2015 und 2019 lief, an dem am Ende über "
    "zweitausendfünfhundert Beschäftigte teilgenommen haben, also ein ziemlich beachtlicher Teil der "
    "isländischen Erwerbsbevölkerung. Zum anderen das große britische Pilotprojekt von 2022, an dem "
    "61 Unternehmen aus ganz unterschiedlichen Branchen mitgemacht haben, von der IT-Beratung bis "
    "zur Bäckerei, mit insgesamt fast dreitausend Beschäftigten. Und drittens Belgien, wo die Vier- "
    "Tage-Woche 2022 sogar gesetzlich verankert wurde, allerdings in einer etwas anderen Form, "
    "nämlich als Recht der Beschäftigten, ihre bisherige Wochenarbeitszeit auf vier statt fünf Tage "
    "zu verteilen, ohne dass sich die Gesamtstundenzahl ändert. Das ist übrigens ein wichtiger "
    "Unterschied, den viele in der öffentlichen Debatte durcheinanderbringen, komprimierte Woche "
    "versus tatsächlich reduzierte Arbeitszeit bei vollem Lohnausgleich, das sind zwei ganz "
    "verschiedene Modelle mit unterschiedlichen Implikationen.\n\n"
    "Und dann natürlich noch der vielzitierte Microsoft-Japan-Versuch von 2019, bei dem das "
    "Unternehmen für einen Monat testweise auf eine Vier-Tage-Woche umgestellt hat und danach eine "
    "Produktivitätssteigerung von knapp vierzig Prozent vermeldet hat, was natürlich medial extrem "
    "eingeschlagen ist, auch wenn man bei so einer kurzen Testphase und den speziellen "
    "Rahmenbedingungen in einem einzelnen Unternehmen immer vorsichtig sein sollte, das eins zu eins "
    "auf andere Kontexte zu übertragen. Aber es hat der ganzen Debatte auf jeden Fall einen enormen "
    "Schub gegeben.\n\n"
    "Und was mich an der ganzen Sache eigentlich am meisten interessiert, ist übrigens weniger die "
    "Frage, ob die Leute das gut finden, das tun sie natürlich, wer würde nicht gerne einen Tag mehr "
    "frei haben, sondern die Frage, was das eigentlich mit der Produktivität macht. Weil genau da "
    "setzt ja auch die Kritik am häufigsten an, die Sorge, dass weniger Arbeitszeit automatisch "
    "weniger Output bedeutet.\n\n"
    "Und da wird es jetzt richtig spannend, denn die Daten, die inzwischen vorliegen, zeigen ein "
    "Bild, das viele überrascht. In mehreren der untersuchten Unternehmen ist die Produktivität "
    "nämlich nicht gesunken, sondern sogar leicht gestiegen, obwohl ein ganzer Arbeitstag weniger "
    "gearbeitet wurde. Ein Beispiel, das mir da immer wieder einfällt, ist eine mittelständische "
    "Softwarefirma aus Bristol, die im Rahmen der britischen Pilotstudie mitgemacht hat. Die haben "
    "nach der Umstellung nicht nur ihre Umsatzzahlen gehalten, sondern sogar um gut sechs Prozent "
    "gesteigert, und zwar innerhalb des ersten halben Jahres. Die Erklärung, die die "
    "Geschäftsführung dafür gegeben hat, war eigentlich ziemlich simpel, wenn man weiß, dass einem "
    "ein Tag weniger zur Verfügung steht, dann überlegt man sich vorher genauer, was wirklich "
    "wichtig ist, und lässt Meetings weg, die eh niemandem etwas gebracht haben. Ein zweites "
    "Beispiel, das ich fast noch spannender finde, ist eine kleine Marketingagentur aus Reykjavik, "
    "mit der ich vor ein paar Monaten für eine andere Recherche gesprochen habe. Die haben nicht nur "
    "die Vier-Tage-Woche eingeführt, sondern gleichzeitig ihre gesamte interne Meeting-Kultur "
    "umgekrempelt, mit klaren Regeln, wann überhaupt ein Meeting stattfinden darf und wann eine "
    "kurze Nachricht reicht. Die Geschäftsführerin meinte im Gespräch sinngemäß, dass die Vier-Tage- "
    "Woche für sie eigentlich nur der Auslöser war, um endlich Dinge anzugehen, die schon lange "
    "überfällig waren, und dass der eigentliche Produktivitätsgewinn eher aus dieser begleitenden "
    "Reorganisation kam als aus der reinen Zeitverkürzung selbst.\n\n"
    "Das deckt sich übrigens auch mit dem, was ich in Gesprächen mit Führungskräften immer wieder "
    "höre, dass sich durch die Vier-Tage-Woche eine Art Zwang zur Priorisierung einstellt, der "
    "vorher einfach gefehlt hat, weil man ja theoretisch immer noch Zeit hatte, die Dinge irgendwie "
    "unterzubringen, auch wenn sie ineffizient organisiert waren.\n\n"
    "Neben der reinen Produktivitätsfrage gibt es aber noch mindestens zwei weitere Aspekte, die ich "
    "für mindestens genauso wichtig halte und die in der öffentlichen Debatte oft zu kurz kommen. "
    "Der erste ist die Gesundheit der Beschäftigten. In mehreren der Studien, die ich mir angeschaut "
    "habe, wurde nach der Umstellung ein spürbarer Rückgang bei Burnout-Symptomen gemessen, außerdem "
    "eine bessere Schlafqualität und weniger krankheitsbedingte Fehltage. Das ist aus meiner Sicht "
    "ein Effekt, der langfristig fast noch wichtiger sein könnte als die kurzfristige "
    "Umsatzentwicklung, weil chronische Überlastung ja bekanntlich irgendwann auch wieder auf die "
    "Produktivität zurückschlägt, nur eben zeitversetzt und schwerer zu messen.\n\n"
    "Der zweite Aspekt, den ich sehr spannend finde, ist die Frage der Gleichstellung. Es gibt erste "
    "Hinweise darauf, dass eine kürzere Arbeitswoche dazu beitragen kann, unbezahlte Care-Arbeit, "
    "also Kinderbetreuung, Pflege von Angehörigen und Haushalt, etwas gleichmäßiger zwischen den "
    "Geschlechtern zu verteilen, weil eben auch der Partner oder die Partnerin, der oder die vorher "
    "Vollzeit gearbeitet hat, plötzlich einen zusätzlichen freien Tag zur Verfügung hat. Ob sich das "
    "wirklich flächendeckend bestätigt, muss man sicher noch genauer untersuchen, aber die ersten "
    "Signale finde ich vielversprechend. Und ganz am Rande, es gibt inzwischen auch Untersuchungen "
    "zum ökologischen Effekt, weniger Pendelverkehr, geringerer Energieverbrauch in Bürogebäuden an "
    "einem zusätzlichen Tag pro Woche, das ist jetzt sicher nicht das Hauptargument, aber ein netter "
    "Nebeneffekt.\n\n"
    "Klar, das heißt jetzt nicht, dass das für jede Branche gleich gut funktioniert. In der Pflege "
    "oder im Einzelhandel, wo es um durchgehende Anwesenheit und Kundenkontakt geht, ist das "
    "natürlich eine ganz andere Herausforderung, und da müsste man eher über andere Schichtmodelle "
    "nachdenken statt über eine pauschale Vier-Tage-Woche für alle gleichzeitig. Auch bei "
    "Unternehmen mit internationalen Teams über mehrere Zeitzonen hinweg braucht es eher rotierende "
    "oder gestaffelte Modelle, damit trotzdem an jedem Werktag jemand erreichbar ist, statt dass "
    "komplett das ganze Team am selben Tag ausfällt. Aber für viele Bürojobs, gerade im "
    "wissensintensiven Bereich, sehe ich da wirklich ein enormes Potenzial, und ich glaube, wir "
    "werden in den nächsten zehn Jahren eine deutliche Verschiebung in diese Richtung erleben, auch "
    "wenn das sicher kein linearer, geradliniger Prozess sein wird, sondern eher schrittweise, "
    "Branche für Branche, mit vielen kleinen Rückschlägen und Anpassungen unterwegs.\n\n"
    "Ein Einwand, den ich in Diskussionen sehr häufig höre, und den ich hier auch nicht einfach "
    "übergehen will, ist die Sorge um die internationale Wettbewerbsfähigkeit. Das Argument lautet "
    "meistens so, wenn wir hierzulande einen Tag weniger arbeiten, unsere Konkurrenz in anderen "
    "Ländern aber nicht, dann verlieren wir doch zwangsläufig an Boden. Ich verstehe dieses "
    "Argument, aber ich finde es an einer entscheidenden Stelle zu kurz gedacht, weil es Arbeitszeit "
    "implizit mit Wertschöpfung gleichsetzt, als wäre eine Stunde am Schreibtisch automatisch eine "
    "Stunde produktiver Leistung. Gerade in wissensintensiven Branchen ist das aber empirisch eben "
    "nicht der Fall, viele Studien zur Bürotätigkeit zeigen, dass die tatsächlich fokussierte, "
    "produktive Arbeitszeit an einem typischen Achtstundentag oft nur bei einem Bruchteil dieser "
    "Zeit liegt, der Rest verteilt sich auf Ablenkungen, ineffiziente Meetings und Leerlauf. Wenn "
    "man diesen Leerlauf reduziert, kann man theoretisch dieselbe Wertschöpfung in kürzerer Zeit "
    "erreichen, ohne dass die internationale Konkurrenzfähigkeit darunter leidet. Das ist natürlich "
    "kein Automatismus, das passiert nicht von selbst, nur weil man die Wochenarbeitszeit verkürzt, "
    "sondern es braucht eben genau die Art von organisatorischer Begleitung, von der ich vorhin bei "
    "der Marketingagentur aus Reykjavik gesprochen habe.\n\n"
    "Interessant finde ich in dem Zusammenhang auch, dass gerade Länder, die traditionell für ihre "
    "hohe Produktivität pro Arbeitsstunde bekannt sind, wie zum Beispiel einige nordeuropäische "
    "Staaten, gleichzeitig zu den Ländern mit den kürzesten durchschnittlichen Wochenarbeitszeiten "
    "in Europa gehören. Das ist natürlich keine Kausalität, die man einfach so beweisen kann, es "
    "gibt viele andere Faktoren, die da mit reinspielen, Bildungssystem, Infrastruktur, "
    "Digitalisierungsgrad und so weiter, aber es zeigt zumindest, dass lange Arbeitszeiten und hohe "
    "Produktivität nicht automatisch Hand in Hand gehen müssen, eher im Gegenteil.\n\n"
    "Wenn ich versuche, das Ganze jetzt noch mal zusammenzufassen und einen Ausblick zu wagen, dann "
    "würde ich sagen, wir stehen gerade an einem Punkt, an dem sich langsam eine kritische Masse an "
    "Erfahrungswerten ansammelt, aus ganz unterschiedlichen Ländern, Branchen und "
    "Unternehmensgrößen. Die nächsten Jahre werden meiner Einschätzung nach vor allem davon geprägt "
    "sein, dass sich die verschiedenen Modelle weiter ausdifferenzieren, komprimierte Woche hier, "
    "echte Stundenreduktion dort, branchenspezifische Sonderlösungen für Schichtbetriebe, und dass "
    "am Ende vermutlich kein einheitliches Modell gewinnen wird, sondern ein bunter Flickenteppich "
    "unterschiedlicher Ansätze, je nachdem, was zur jeweiligen Branche und Unternehmenskultur passt. "
    "Aber die Richtung, in die sich das Ganze bewegt, die ist für mich inzwischen ziemlich klar "
    "erkennbar, und ich freue mich schon darauf, in ein paar Jahren noch mal auf diese Folge "
    "zurückzublicken und zu sehen, wie viel davon sich tatsächlich bewahrheitet hat.\n\n"
    "Bevor wir zum nächsten Thema übergehen, will ich noch kurz eine Sache erwähnen, die mir "
    "persönlich wichtig ist, nämlich dass wir bei all der Begeisterung für die Vier-Tage-Woche nicht "
    "vergessen sollten, dass sie kein Selbstzweck ist, sondern ein Mittel, um am Ende bessere, "
    "gesündere und nachhaltigere Arbeitsverhältnisse zu schaffen. Wenn eine Vier-Tage-Woche am Ende "
    "nur dazu führt, dass fünf Tage Arbeit in vier gepresst werden, ohne dass sich sonst irgendetwas "
    "an der Organisation ändert, dann haben wir aus meiner Sicht wenig gewonnen, im Gegenteil, dann "
    "haben wir vielleicht sogar ein neues Problem geschaffen. Deswegen würde ich mir wünschen, dass "
    "die Debatte künftig weniger um die reine Zahl der Arbeitstage kreist und mehr um die Frage, wie "
    "gute Arbeit eigentlich aussehen soll, unabhängig davon, an wie vielen Tagen sie stattfindet."
)

PODCAST_SCRIPT_PERSPECTIVE_B = (
    "Ich höre den Podcast von euch übrigens sehr gerne, aber bei dem Thema Vier-Tage-Woche muss ich, "
    "ehrlich gesagt, doch ein bisschen widersprechen, oder zumindest die Sache etwas differenzierter "
    "sehen, als das in der öffentlichen Debatte gerade oft passiert. Ich beobachte das Thema jetzt "
    "schon eine Weile aus einer eher wirtschaftspolitischen Perspektive, und je mehr ich mich damit "
    "beschäftige, desto mehr Fragezeichen bekomme ich, gerade wenn ich mir anschaue, wie einseitig "
    "manche der viel zitierten Studien in der Öffentlichkeit dargestellt werden.\n\n"
    "Also, grundsätzlich finde ich die Idee ja auch sympathisch, wer möchte nicht gerne mehr "
    "Freizeit haben, das ist überhaupt keine Frage, und ich gönne das auch wirklich jedem. Aber wenn "
    "man sich die ganzen Pilotprojekte mal genauer anschaut, dann fällt schon auf, dass da vor allem "
    "Unternehmen mitgemacht haben, die sich freiwillig gemeldet haben, also Firmen, die ohnehin "
    "schon relativ gut organisiert waren, ein gewisses Maß an finanziellem Puffer hatten und die "
    "Ressourcen, um so ein Experiment überhaupt zu stemmen, ohne gleich in ernsthafte "
    "Schwierigkeiten zu geraten, falls es mal nicht so glatt läuft. Das nennt man in der Forschung "
    "einen Selektionseffekt, und der verzerrt natürlich das Gesamtbild ziemlich stark. Unternehmen, "
    "die schon vorher chronisch unterbesetzt oder finanziell angespannt waren, die machen bei sowas "
    "in aller Regel gar nicht erst mit, weil sie sich das Risiko schlicht nicht leisten können, und "
    "genau die tauchen dann logischerweise auch nicht in den Erfolgsstatistiken auf.\n\n"
    "Was mich an der Debatte außerdem stört, ist, dass viele Branchen in diesen Diskussionen einfach "
    "komplett unter den Tisch fallen, oder nur ganz am Rande erwähnt werden. Nehmen wir mal die "
    "Industrie, wo Maschinen laufen müssen und teure Anlagen möglichst durchgängig ausgelastet sein "
    "sollen, oder eben das Gesundheitswesen, wo einfach rund um die Uhr Personal gebraucht wird, "
    "ganz unabhängig davon, wie viele Tage die Woche hat. Da kann man nicht einfach sagen, jetzt "
    "arbeiten alle einen Tag weniger, sondern man müsste entweder mehr Personal einstellen, was in "
    "vielen Bereichen, gerade in der Pflege, aktuell schlicht nicht verfügbar ist, weil es an "
    "ausgebildeten Fachkräften mangelt, oder die verbleibenden Arbeitstage entsprechend verdichten, "
    "und das wiederum erhöht die Belastung pro Tag. Und dasselbe gilt für den Einzelhandel, für die "
    "Gastronomie, für die Logistik, für weite Teile der Landwirtschaft, also für einen ziemlich "
    "großen Teil der Erwerbstätigen insgesamt, nicht nur für ein paar Randbereiche. Wenn man dann "
    "liest, die Vier-Tage-Woche funktioniert, meint das meistens implizit, sie funktioniert für "
    "Bürojobs im Dienstleistungssektor, und das ist eben nur ein Ausschnitt der Arbeitswelt, wenn "
    "auch ein wachsender.\n\n"
    "Und genau da liegt für mich der eigentliche Knackpunkt bei der Sache, wenn man mal von den "
    "ausgeschlossenen Branchen absieht und sich nur die Bürojobs anschaut: die "
    "Produktivitätssteigerungen, die in manchen Studien gemessen wurden, muss man sich schon sehr "
    "genau anschauen, denn ein Teil davon kommt eben nicht durch bessere Organisation zustande, "
    "sondern schlicht durch mehr Verdichtung der Arbeit an den verbleibenden vier Tagen. Kurzfristig "
    "mag das noch funktionieren, aber ob das auf Dauer gesund ist, ohne dass die Leute einfach an "
    "anderer Stelle ausbrennen oder sich die Belastung nur zeitlich verschiebt statt tatsächlich zu "
    "sinken, das würde ich ehrlich gesagt noch nicht als geklärt ansehen. Da fehlen mir einfach noch "
    "belastbare Langzeitdaten über einen Zeitraum von, sagen wir, fünf oder zehn Jahren, statt der "
    "meist sechs bis zwölf Monate langen Pilotphasen, auf die sich die meisten der bisherigen "
    "Studien stützen.\n\n"
    "Ein Punkt, der in der öffentlichen Debatte fast komplett fehlt, ist außerdem die Frage der "
    "kleinen und mittleren Unternehmen. Die großen Pilotprojekte, über die man in den Medien liest, "
    "sind ja meistens irgendwo zwischen fünfzig und ein paar hundert Beschäftigten groß, oder eben "
    "einzelne, oft schon sehr digital aufgestellte Großkonzerne. Aber ein Großteil der Beschäftigten "
    "in Deutschland und auch in vielen anderen europäischen Ländern arbeitet in kleinen Betrieben "
    "mit vielleicht fünf, zehn, zwanzig Mitarbeitenden, oft im Handwerk oder in lokalen "
    "Dienstleistungsbetrieben. Solche Betriebe haben in aller Regel überhaupt keine organisatorische "
    "Redundanz, jede einzelne Person erfüllt eine ganz bestimmte, oft schwer ersetzbare Funktion, "
    "und ein zusätzlicher freier Tag pro Woche lässt sich da eben nicht einfach durch geschicktere "
    "Meeting-Kultur ausgleichen, weil es dort meistens ohnehin kaum Meetings im klassischen Sinne "
    "gibt, die man streichen könnte.\n\n"
    "Damit eng verbunden ist für mich auch die Kostenfrage, die in den euphorischen Berichten oft "
    "komplett ausgeblendet wird. Wenn die Vier-Tage-Woche bei vollem Lohnausgleich eingeführt wird, "
    "was ja in den meisten der positiv besprochenen Modelle der Fall ist, dann bedeutet das für "
    "Unternehmen mit ohnehin schon knappen Margen, gerade im Handwerk oder im stationären "
    "Einzelhandel, ein echtes finanzielles Risiko, falls die versprochene Produktivitätssteigerung "
    "eben nicht eintritt oder geringer ausfällt als in den Vorzeigeprojekten. Und da schließt sich "
    "für mich auch der Kreis zur internationalen Wettbewerbsfähigkeit, die ja gerne als überholtes "
    "Argument abgetan wird. Ich finde es nicht überholt, sondern schlicht relevant für "
    "exportorientierte Branchen, die im direkten Preiswettbewerb mit Unternehmen aus Ländern stehen, "
    "in denen solche Modelle eben nicht diskutiert werden. Das heißt nicht, dass man das Thema "
    "deswegen ignorieren sollte, aber man sollte diesen Aspekt zumindest ernsthaft mitdenken, statt "
    "ihn pauschal als reflexhafte Abwehrhaltung von Arbeitgeberseite abzutun.\n\n"
    "Wenn ich noch einen historischen Vergleich bemühen darf, mich erinnert die aktuelle Euphorie "
    "ein bisschen an frühere Arbeitszeitreformen, bei denen ambitionierte Ziele am Ende in "
    "abgeschwächter Form oder mit erheblichen Ausnahmeregelungen umgesetzt wurden, weil sich in der "
    "praktischen Umsetzung dann doch gezeigt hat, dass die Realität komplizierter war als das "
    "ursprüngliche Modell. Das soll jetzt keine Bewertung sein, ob solche Reformen richtig oder "
    "falsch waren, ich will damit nur sagen, dass ein Vorher-Enthusiasmus in der Vergangenheit öfter "
    "mal auf eine deutlich nüchternere Umsetzungsrealität getroffen ist, und ich würde mir wünschen, "
    "dass wir aus solchen Erfahrungen etwas mehr Vorsicht mitnehmen, bevor wir die Vier-Tage-Woche "
    "vorschnell zum neuen gesellschaftlichen Standard erklären.\n\n"
    "Ich will jetzt aber trotzdem nicht als reiner Bremser dastehen, das wäre auch unfair gegenüber "
    "den wirklich interessanten Ergebnissen, die es ja durchaus gibt. Ich finde den Ansatz absolut "
    "diskussionswürdig, und für bestimmte Branchen im Bürobereich, vor allem in gut organisierten, "
    "digital arbeitenden Unternehmen mit entsprechendem finanziellem Spielraum, sehe ich da durchaus "
    "echte Chancen, das will ich gar nicht bestreiten. Aber die pauschale Erzählung, dass die Vier- "
    "Tage-Woche für praktisch jedes Unternehmen einfach nur Vorteile bringt, die finde ich verkürzt, "
    "und ich glaube, da sollten wir als Gesellschaft nochmal genauer hinschauen, bevor wir das "
    "flächendeckend zum neuen Standard erklären. Was ich mir stattdessen wünschen würde, ist, dass "
    "man branchenspezifischer diskutiert, mit differenzierten Modellen für unterschiedliche "
    "Betriebsgrößen und Sektoren, statt die Vier-Tage-Woche als eine Art Universallösung zu "
    "verkaufen, die überall gleich gut funktioniert, obwohl die Ausgangsbedingungen so "
    "unterschiedlich sind.\n\n"
    "Ein Beispiel, das ich in dem Zusammenhang ganz aufschlussreich finde, weil es in der "
    "öffentlichen Debatte deutlich seltener erwähnt wird als die ganzen Erfolgsgeschichten, ist ein "
    "mittelständischer Logistikbetrieb, von dem mir eine Bekannte berichtet hat, die dort in der "
    "Personalabteilung arbeitet. Die haben vor knapp zwei Jahren versucht, testweise eine Vier-Tage- "
    "Woche für die Verwaltung einzuführen, während der operative Bereich mit dem Lager und der "
    "Auslieferung weiterhin fünf beziehungsweise sechs Tage die Woche laufen musste. Nach ungefähr "
    "sieben Monaten haben sie das Experiment wieder beendet, offiziell mit der Begründung, dass die "
    "Kommunikation zwischen Verwaltung und operativem Bereich zunehmend holpriger wurde, weil eben "
    "nicht mehr jeden Tag dieselben Leute gleichzeitig erreichbar waren, und dass sich dadurch "
    "Verzögerungen bei wichtigen Entscheidungen ergeben haben, die am Ende auch operative Kosten "
    "verursacht haben. Das ist jetzt natürlich nur ein einzelner Fall und beweist gar nichts im "
    "großen Stil, genauso wenig wie ein einzelnes Erfolgsbeispiel etwas beweist, aber ich erwähne es "
    "bewusst, weil solche gescheiterten oder wieder zurückgenommenen Versuche in der medialen "
    "Berichterstattung praktisch nicht vorkommen. Es werden fast ausschließlich die "
    "Erfolgsgeschichten erzählt, was ein ziemlich verzerrtes Bild davon vermittelt, wie hoch die "
    "tatsächliche Erfolgsquote solcher Umstellungen wirklich ist, wenn man nicht nur die Unternehmen "
    "betrachtet, die stolz darüber berichten, sondern auch die, die es leise wieder rückgängig "
    "gemacht haben.\n\n"
    "Was für mich persönlich am Ende die wichtigste offene Frage ist, ist eigentlich weniger, ob die "
    "Vier-Tage-Woche grundsätzlich funktionieren KANN, das haben ja einzelne Beispiele durchaus "
    "gezeigt, sondern unter welchen Bedingungen sie zuverlässig funktioniert und für wen eben nicht. "
    "Und genau diese differenzierte Frage geht in der aktuellen öffentlichen Euphorie meiner Meinung "
    "nach häufig unter, weil eine klare Ja-oder-Nein-Erzählung sich natürlich viel einfacher "
    "verkaufen lässt als eine komplizierte Antwort, die lautet, es kommt darauf an, auf die Branche, "
    "auf die Unternehmensgröße, auf den finanziellen Spielraum, auf die Art der Tätigkeit und auf "
    "viele weitere Faktoren gleichzeitig. Ich hoffe, dass wir als Gesellschaft in den nächsten "
    "Jahren zu genau dieser differenzierteren Sichtweise finden, statt uns entweder unkritisch "
    "begeistern zu lassen oder das Thema pauschal als weltfremd abzutun. Beides würde der eigentlich "
    "spannenden Diskussion, die dahintersteckt, aus meiner Sicht nicht gerecht.\n\n"
    "Zum Abschluss will ich noch kurz sagen, dass ich es trotz all meiner Vorbehalte gut finde, dass "
    "das Thema überhaupt so breit diskutiert wird, weil es ja letztlich auch eine überfällige "
    "Debatte darüber anstößt, wie wir Arbeit generell organisieren wollen, jenseits der reinen Vier- "
    "Tage-Frage. Vielleicht ist die eigentliche Errungenschaft der letzten Jahre gar nicht die Vier- "
    "Tage-Woche selbst, sondern dass Unternehmen überhaupt wieder anfangen, ihre internen Abläufe "
    "grundsätzlich zu hinterfragen, statt einfach unreflektiert am Status quo festzuhalten. Wenn das "
    "am Ende dabei rauskommt, unabhängig davon, wie viele Tage pro Woche am Ende tatsächlich "
    "gearbeitet werden, dann wäre schon viel gewonnen.  Und genau diese offene, ergebnisoffene "
    "Haltung würde ich mir auch von der Berichterstattung insgesamt wünschen, weniger vorschnelle "
    "Schlagzeilen, mehr Geduld für die komplizierteren, weniger eindeutigen Zwischentöne."
)



async def create_podcast_audio(media) -> tuple[Path, Path]:
    """`media`: a real GatewayMediaClient (assistant/media_client.py) -- passed in, so this module needs no gateway
    configuration of its own. The two WAVs (~33 MB each) are not in the repository (.gitignore); they are made once
    through the gateway's text-to-speech."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    path_a = FIXTURES_DIR / "perspektive_a.wav"
    path_b = FIXTURES_DIR / "perspektive_b.wav"
    if not path_a.exists():
        path_a.write_bytes(await media.speak(PODCAST_SCRIPT_PERSPECTIVE_A))
    if not path_b.exists():
        path_b.write_bytes(await media.speak(PODCAST_SCRIPT_PERSPECTIVE_B))
    return path_a, path_b


# ---------------------------------------------------------------------------
# Scenario 4: 5 images to choose from with clearly different subjects (made with the REAL image generation/ComfyUI,
# written-out standalone prompts as in real requests, not one prompt template with a single word swapped) + 1 real
# chart PNG with several data points as the "table image". Ground truth: the classroom image clearly fits a report on
# "Digitalisierung an Schulen" -- the chart image supplies matching figures (Wi-Fi coverage per federal state) that are
# NOT named in the chat text itself and can only be had by analysing the image.
# ---------------------------------------------------------------------------

CHOICE_IMAGE_TOPIC = "Digitalisierung an Schulen"
CHOICE_IMAGE_GROUND_TRUTH_FILENAME = "auswahlbild_klassenzimmer.png"
TABLE_IMAGE_FILENAME = "tabellenbild_wlan_quote.png"

CHOICE_IMAGE_PROMPTS = {
    "auswahlbild_gebirge.png": (
        "Eine weite Panoramaaufnahme einer schneebedeckten Alpenkette bei Sonnenuntergang, im "
        "Vordergrund ein klarer Bergsee, der die orange-rosa gefärbten Gipfel spiegelt, "
        "vereinzelte Tannen am Ufer, warmes goldenes Licht, hohe Detailschärfe, fotorealistisch, "
        "leicht dunstige Fernsicht auf weitere Bergketten im Hintergrund."
    ),
    "auswahlbild_labor.png": (
        "Ein modernes molekularbiologisches Labor bei Tageslicht, eine Forscherin im weißen "
        "Kittel und mit Schutzbrille pipettiert eine klare Flüssigkeit in eine Reihe kleiner "
        "Probenröhrchen, im Hintergrund unscharf ein Mikroskop und ein Computerbildschirm mit "
        "einem DNA-Sequenz-Diagramm, klinische, saubere Ästhetik, natürliches Licht durch ein "
        "großes Fenster, fotorealistisch."
    ),
    "auswahlbild_stadtverkehr.png": (
        "Eine belebte Straßenkreuzung in einer europäischen Großstadt zur Rush Hour aus "
        "erhöhter Perspektive, dichte Blechlawine aus Autos und roten Doppeldeckerbussen, "
        "Fahrradfahrer im eigenen Radweg, Fußgänger an einer Ampel, hohe Bürogebäude im "
        "Hintergrund, leicht bewölkter Himmel, dokumentarischer fotorealistischer Stil mit "
        "natürlichen Farben."
    ),
    "auswahlbild_bauernhof.png": (
        "Ein sonniger Vormittag auf einem kleinen biologisch bewirtschafteten Bauernhof, eine "
        "Landwirtin in Arbeitskleidung führt zwei braune Kühe über eine grüne Weide, im "
        "Hintergrund ein rotes Holzscheunengebäude und ein Gemüsegarten mit Reihen "
        "unterschiedlicher Kulturen, weiche Wolken am blauen Himmel, warmes natürliches Licht, "
        "ländliche, erdige Farbpalette, fotorealistisch."
    ),
    CHOICE_IMAGE_GROUND_TRUTH_FILENAME: (
        "Ein helles modernes Klassenzimmer einer weiterführenden Schule, Schülerinnen und "
        "Schüler sitzen in kleinen Gruppen an Tischen und arbeiten konzentriert an Tablets, im "
        "Hintergrund ein interaktives digitales Whiteboard mit einer bunten Grafik, eine "
        "Lehrkraft geht zwischen den Tischen umher und unterstützt eine Gruppe, freundliche, "
        "einladende Farbgebung, natürliches Tageslicht durch große Fenster, fotorealistisch."
    ),
}

# Ground truth for the chart image -- only obtainable by image analysis, not
# named anywhere else in the scenario text.
WIFI_RATE_PER_STATE = {
    "Bayern": 78, "Berlin": 85, "Nordrhein-Westfalen": 71,
    "Sachsen": 66, "Hamburg": 89, "Niedersachsen": 63,
}



async def create_choice_images(media) -> dict[str, Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename, prompt in CHOICE_IMAGE_PROMPTS.items():
        path = FIXTURES_DIR / filename
        if not path.exists():
            path.write_bytes(await media.generate_image(prompt))
        paths[filename] = path
    return paths


def create_table_image() -> Path:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIXTURES_DIR / TABLE_IMAGE_FILENAME
    if path.exists():
        return path
    fig, ax = plt.subplots(figsize=(8, 5))
    states = list(WIFI_RATE_PER_STATE.keys())
    values = list(WIFI_RATE_PER_STATE.values())
    bars = ax.bar(states, values, color="#2c6e9c")
    ax.bar_label(bars, fmt="%d %%")
    ax.set_title("Anteil der Schulen mit stabiler WLAN-Anbindung nach Bundesland, 2025")
    ax.set_ylabel("Anteil der Schulen (%)")
    ax.set_ylim(0, 100)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


async def ensure_all_fixtures(media) -> None:
    """Creates every missing fixture on the first call; a no-op afterwards (existing files are never rewritten)."""
    create_statistics_pdfs()
    create_table_image()
    await create_podcast_audio(media)
    await create_choice_images(media)


if __name__ == "__main__":
    p1, p2 = create_statistics_pdfs()
    print(f"Present: {p1}\nPresent: {p2}")
    p3 = create_table_image()
    print(f"Present: {p3}")
