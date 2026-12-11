from assistant import capabilities
from assistant import jobs as jobs_module
from assistant.tools.registry import Result


def _step(tool="test.x"):
    return jobs_module.JobStep(
        id="s1", job_id="j1", ordinal=0, tool=tool, arguments_json="{}",
        status="done", reason=None, result_json=None,
        started_at=None, finished_at=None, error=None,
    )


def _find(name, candidates):
    [hit] = [c for c in candidates if c.name == name]
    return hit


def test_matching_filters_by_artifact_mime(ctx, storage, project):
    csv_file = storage.new_file(
        project.id, path="", name="a.csv", content=b"a,b\n1,2\n", origin="generated", mime="text/csv"
    )
    png_file = storage.new_file(
        project.id, path="", name="a.png", content=b"x", origin="generated", mime="image/png"
    )

    matching_csv = capabilities.matching(_step(), Result(artifacts=[csv_file]))
    matching_png = capabilities.matching(_step(), Result(artifacts=[png_file]))

    assert any(c.name == "table.check_csv_well_formed" for c in matching_csv)
    assert matching_png == []


def test_matching_without_artifacts_is_empty(ctx):
    assert capabilities.matching(_step(), Result(data={"x": 1})) == []


def test_check_csv_reports_ok_for_consistent_columns(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"a,b\n1,2\n3,4\n", origin="generated", mime="text/csv"
    )
    result = Result(artifacts=[file])
    c = _find("table.check_csv_well_formed", capabilities.matching(_step(), result))

    finding = c.function(ctx, result)

    assert finding.ok is True


def test_check_csv_reports_problem_for_inconsistent_columns(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.csv", content=b"a,b\n1,2\n3\n", origin="generated", mime="text/csv"
    )
    result = Result(artifacts=[file])
    c = _find("table.check_csv_well_formed", capabilities.matching(_step(), result))

    finding = c.function(ctx, result)

    assert finding.ok is False
    assert "3" in finding.message


def test_check_html_reports_ok_for_balanced_tags(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.html", content=b"<html><body><p>x</p></body></html>",
        origin="generated", mime="text/html",
    )
    result = Result(artifacts=[file])
    c = _find("document.check_html_valid", capabilities.matching(_step(), result))

    finding = c.function(ctx, result)

    assert finding.ok is True


def test_check_html_reports_problem_for_unbalanced_tags(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.html", content=b"<html><body><p>x</body></html>",
        origin="generated", mime="text/html",
    )
    result = Result(artifacts=[file])
    c = _find("document.check_html_valid", capabilities.matching(_step(), result))

    finding = c.function(ctx, result)

    assert finding.ok is False


def test_check_html_ignores_self_closing_tags(ctx, storage, project):
    file = storage.new_file(
        project.id, path="", name="a.html",
        content=b"<html><body><img src='x.png'><br></body></html>",
        origin="generated", mime="text/html",
    )
    result = Result(artifacts=[file])
    c = _find("document.check_html_valid", capabilities.matching(_step(), result))

    finding = c.function(ctx, result)

    assert finding.ok is True
