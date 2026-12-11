import json

from assistant import jobs as jobs_module
from assistant import threads as threads_module


def _thread(conn, project):
    return threads_module.create(conn, project.id, title="Test")


def test_create_makes_a_running_job_with_started_at(conn, project):
    t = _thread(conn, project)

    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"Do something"')

    assert job.id
    assert job.status == "running"
    assert job.goal_json == '"Do something"'
    assert job.started_at is not None
    assert job.confirmed_at is None
    assert job.finished_at is None
    assert job.required_tools_json is None
    assert job.required_counts_json is None


def test_add_required_counts_sets_the_first_mapping(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.add_required_counts(conn, job.id, {"image.generate": 10})

    assert json.loads(updated.required_counts_json) == {"image.generate": 10}


def test_add_required_counts_takes_the_maximum_instead_of_replacing(conn, project):
    # Like add_required_tools: a count promised once must not drop again
    # through a later, smaller number.
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.add_required_counts(conn, job.id, {"image.generate": 10})

    updated = jobs_module.add_required_counts(conn, job.id, {"image.generate": 3, "chart.bar": 2})

    assert json.loads(updated.required_counts_json) == {"image.generate": 10, "chart.bar": 2}


def test_add_required_counts_accepts_a_per_category_mapping(conn, project):
    # Composite goals (e.g. "3 kinds of tree, 2 pictures each") need a count
    # PER named part, not only a total -- otherwise a lopsided split (2/3/1)
    # passes the plain sum check although "2 each" wasn't kept.
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.add_required_counts(
        conn, job.id, {"image.generate": {"walnut": 2, "cherry": 2, "apple": 2}}
    )

    assert json.loads(updated.required_counts_json) == {
        "image.generate": {"walnut": 2, "cherry": 2, "apple": 2}
    }


def test_add_required_counts_per_category_takes_the_maximum_per_category(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.add_required_counts(conn, job.id, {"image.generate": {"walnut": 2, "cherry": 2}})

    updated = jobs_module.add_required_counts(
        conn, job.id, {"image.generate": {"cherry": 1, "apple": 3}}
    )

    assert json.loads(updated.required_counts_json) == {
        "image.generate": {"walnut": 2, "cherry": 2, "apple": 3}
    }


def test_add_required_tools_sets_the_first_list(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.add_required_tools(conn, job.id, ["a", "b"])

    assert json.loads(updated.required_tools_json) == ["a", "b"]


def test_add_required_tools_unites_instead_of_replacing(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.add_required_tools(conn, job.id, ["a", "b"])

    updated = jobs_module.add_required_tools(conn, job.id, ["b", "c"])

    assert set(json.loads(updated.required_tools_json)) == {"a", "b", "c"}


def test_get_finds_a_created_job(conn, project):
    t = _thread(conn, project)
    created = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    assert jobs_module.get(conn, created.id) == created


def test_jobs_for_thread_returns_only_its_own_jobs_in_order(conn, project):
    t = _thread(conn, project)
    other_thread = _thread(conn, project)
    own_a = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"a"')
    own_b = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"b"')
    jobs_module.create(conn, thread_id=other_thread.id, project_id=project.id, goal_json='"c"')

    found = jobs_module.jobs_for_thread(conn, t.id)

    assert [j.id for j in found] == [own_a.id, own_b.id]


def test_get_unknown_id_returns_none(conn):
    assert jobs_module.get(conn, "does-not-exist") is None


def test_set_status_awaiting_confirmation_pauses_the_job(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.set_status(conn, job.id, "awaiting_confirmation")

    assert updated.status == "awaiting_confirmation"
    assert updated.finished_at is None


def test_set_confirmed_stores_the_time(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.set_status(conn, job.id, "awaiting_confirmation")

    updated = jobs_module.set_confirmed(conn, job.id)

    assert updated.confirmed_at is not None


def test_set_status_done_sets_finished_at(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.set_status(conn, job.id, "done")

    assert updated.status == "done"
    assert updated.finished_at is not None


def test_set_status_failed_stores_the_error_text(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    updated = jobs_module.set_status(conn, job.id, "failed", error="broken")

    assert updated.status == "failed"
    assert updated.error == "broken"
    assert updated.finished_at is not None


def test_create_step_and_defaults(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    step = jobs_module.create_step(
        conn, job.id, ordinal=0, tool="chart.bar", arguments_json='{"title": "x"}'
    )

    assert step.job_id == job.id
    assert step.ordinal == 0
    assert step.tool == "chart.bar"
    assert step.status == "waiting"
    assert step.result_json is None
    assert step.category is None


def test_create_step_with_category(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    step = jobs_module.create_step(
        conn, job.id, ordinal=0, tool="image.generate", arguments_json="{}",
        category="walnut",
    )

    assert step.category == "walnut"


def test_create_step_with_status_proposed(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')

    step = jobs_module.create_step(
        conn, job.id, ordinal=0, tool="files.archive", arguments_json="{}",
        status="proposed",
    )

    assert step.status == "proposed"


def test_list_steps_orders_by_ordinal(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    jobs_module.create_step(conn, job.id, ordinal=1, tool="b", arguments_json="{}")
    jobs_module.create_step(conn, job.id, ordinal=0, tool="a", arguments_json="{}")

    steps = jobs_module.list_steps(conn, job.id)

    assert [s.tool for s in steps] == ["a", "b"]


def test_set_step_status_stores_result_and_finished_at(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    step = jobs_module.create_step(conn, job.id, ordinal=0, tool="a", arguments_json="{}")

    updated = jobs_module.set_step_status(
        conn, step.id, "done", result_json='{"ok": true}'
    )

    assert updated.status == "done"
    assert updated.result_json == '{"ok": true}'
    assert updated.finished_at is not None


def test_set_step_status_running_sets_started_at(conn, project):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    step = jobs_module.create_step(conn, job.id, ordinal=0, tool="a", arguments_json="{}")

    updated = jobs_module.set_step_status(conn, step.id, "running")

    assert updated.started_at is not None


def test_add_and_list_artifacts(conn, project, storage):
    t = _thread(conn, project)
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"x"')
    file = storage.new_file(
        project.id, path="", name="a.png", content=b"x", origin="generated", mime="image/png"
    )

    artifact = jobs_module.add_artifact(conn, job.id, file_id=file.id, kind="chart", title="A")

    listed = jobs_module.list_artifacts(conn, job.id)
    assert [a.id for a in listed] == [artifact.id]
    assert listed[0].file_id == file.id
    assert listed[0].title == "A"
