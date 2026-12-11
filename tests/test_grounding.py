"""The final answer's figures must come from somewhere: the goal, the conversation or a tool's result. Found live
2026-12-11: asked when a lighthouse was built, the model read an article that didn't say and answered "1872, 33 m"
-- both invented. The check is deliberately simple (figures as written, separators ignored): it only decides whether
the loop asks the model once more, it never rewrites an answer."""
from assistant.grounding import ungrounded_figures


def test_invented_figures_are_found():
    sources = ["Der Leuchtturm Roter Sand wurde 1883–1885 gebaut und ist 52,5 m hoch."]
    answer = "Er wurde 1872 erbaut und ist etwa 33 Meter hoch."
    assert ungrounded_figures(answer, sources) == ["1872", "33"]


def test_figures_from_the_sources_pass_whatever_the_separators():
    sources = ['{"text": "Durchmesser von knapp 4880 Kilometern, 1883\\u20131885, 52,5 m, 12.345 Einwohner"}']
    answer = "Merkur: 4.880 km (4,880 km); gebaut 1883-1885; 52.5 m hoch; 12345 Einwohner."
    assert ungrounded_figures(answer, sources) == []


def test_single_digits_are_ignored():
    assert ungrounded_figures("Es gibt 3 Gründe und 2 Quellen.", []) == []


def test_figures_from_the_goal_count_as_grounded():
    assert ungrounded_figures("Bis 2030 sind es 4 Jahre.", ["Was passiert bis 2030?"]) == []


def test_each_figure_named_once_in_order():
    assert ungrounded_figures("1872, dann 1872 und 1900", ["nichts"]) == ["1872", "1900"]


def test_figures_inside_urls_and_file_names_are_not_counted():
    answer = "Quelle: https://de.wikipedia.org/wiki/Roter_Sand?oldid=241234567 und bericht-2026-11.csv"
    assert ungrounded_figures(answer, []) == []


def test_no_answer_no_figures():
    assert ungrounded_figures("", ["1"]) == [] and ungrounded_figures(None, []) == []
