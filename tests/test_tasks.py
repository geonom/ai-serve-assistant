from assistant import projects as projects_module
from assistant import tasks as tasks_module


def test_create_makes_task(conn, project):
    t = tasks_module.create(conn, project.id, title="Write report", created_by_display_name="Alice")

    assert t.id
    assert t.project_id == project.id
    assert t.title == "Write report"
    assert t.done_at is None
    assert t.due_at is None
    assert t.created_by_display_name == "Alice"
    assert t.created_at


def test_create_with_due_date(conn, project):
    t = tasks_module.create(
        conn, project.id, title="X", created_by_display_name="Alice", due_at="2026-09-01"
    )

    assert t.due_at == "2026-09-01"


def test_get_finds_created_task(conn, project):
    created = tasks_module.create(conn, project.id, title="X", created_by_display_name="Alice")

    read = tasks_module.get(conn, created.id)

    assert read == created


def test_get_unknown_id_returns_none(conn):
    assert tasks_module.get(conn, "does-not-exist") is None


def test_for_project_returns_only_its_own_tasks(conn, project):
    other_project = projects_module.create(conn, name="Other", kind="personal")
    own = tasks_module.create(conn, project.id, title="Mine", created_by_display_name="Alice")
    tasks_module.create(conn, other_project.id, title="Someone else's", created_by_display_name="Bob")

    tasks = tasks_module.for_project(conn, project.id)

    assert [t.id for t in tasks] == [own.id]


def test_for_project_includes_done_by_default(conn, project):
    t = tasks_module.create(conn, project.id, title="X", created_by_display_name="Alice")
    tasks_module.mark_done(conn, t.id)

    tasks = tasks_module.for_project(conn, project.id)

    assert [x.id for x in tasks] == [t.id]


def test_for_project_without_done_hides_done_tasks(conn, project):
    open_task = tasks_module.create(conn, project.id, title="Open", created_by_display_name="Alice")
    done = tasks_module.create(conn, project.id, title="Done", created_by_display_name="Alice")
    tasks_module.mark_done(conn, done.id)

    tasks = tasks_module.for_project(conn, project.id, include_done=False)

    assert [x.id for x in tasks] == [open_task.id]


def test_mark_done_and_mark_open(conn, project):
    t = tasks_module.create(conn, project.id, title="X", created_by_display_name="Alice")

    done = tasks_module.mark_done(conn, t.id)
    assert done.done_at is not None

    reopened = tasks_module.mark_open(conn, t.id)
    assert reopened.done_at is None


def test_delete_removes_task(conn, project):
    t = tasks_module.create(conn, project.id, title="X", created_by_display_name="Alice")

    tasks_module.delete(conn, t.id)

    assert tasks_module.get(conn, t.id) is None


def test_open_for_projects_only_open_ones_across_several_projects(conn, project):
    other = projects_module.create(conn, name="Other", kind="personal")
    open1 = tasks_module.create(conn, project.id, title="Open1", created_by_display_name="Alice")
    open2 = tasks_module.create(conn, other.id, title="Open2", created_by_display_name="Alice")
    done = tasks_module.create(conn, project.id, title="Done", created_by_display_name="Alice")
    tasks_module.mark_done(conn, done.id)

    tasks = tasks_module.open_for_projects(conn, [project.id, other.id])

    assert {t.id for t in tasks} == {open1.id, open2.id}


def test_open_for_projects_empty_list_returns_empty_list(conn):
    assert tasks_module.open_for_projects(conn, []) == []
