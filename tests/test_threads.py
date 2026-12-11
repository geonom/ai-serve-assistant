import pytest

from assistant import settings as settings_module
from assistant import threads as threads_module


def test_create_makes_a_thread(conn, project):
    t = threads_module.create(conn, project.id, title="First conversation")

    assert t.id
    assert t.project_id == project.id
    assert t.title == "First conversation"
    assert t.created_at
    assert t.system_prompt is None


def test_get_finds_a_created_thread(conn, project):
    created = threads_module.create(conn, project.id, title="Test")

    read = threads_module.get(conn, created.id)

    assert read == created


def test_get_unknown_id_returns_none(conn):
    assert threads_module.get(conn, "does-not-exist") is None


def test_list_for_project_returns_only_its_own_threads(conn, project):
    from assistant import projects as projects_module

    other_project = projects_module.create(conn, name="Other", kind="personal")
    own = threads_module.create(conn, project.id, title="Mine")
    threads_module.create(conn, other_project.id, title="Someone else's")

    listed = threads_module.list_for_project(conn, project.id)

    assert [t.id for t in listed] == [own.id]


def test_add_and_list_messages(conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    threads_module.add_message(conn, t.id, role="user", content="Hello")
    threads_module.add_message(conn, t.id, role="assistant", content="Hello back")

    messages = threads_module.list_messages(conn, t.id)

    assert [(m.role, m.content) for m in messages] == [
        ("user", "Hello"),
        ("assistant", "Hello back"),
    ]


def test_messages_come_in_creation_order(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    for text in ["one", "two", "three"]:
        threads_module.add_message(conn, t.id, role="user", content=text)

    messages = threads_module.list_messages(conn, t.id)

    assert [m.content for m in messages] == ["one", "two", "three"]


def test_set_system_prompt_stores_and_reads_back(conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    updated = threads_module.set_system_prompt(conn, t.id, "Always answer in German.")

    assert updated.system_prompt == "Always answer in German."
    assert threads_module.get(conn, t.id).system_prompt == "Always answer in German."


def test_set_system_prompt_to_none_removes_the_override(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Set first.")

    updated = threads_module.set_system_prompt(conn, t.id, None)

    assert updated.system_prompt is None
    assert threads_module.get(conn, t.id).system_prompt is None


def test_rename_changes_title(conn, project):
    t = threads_module.create(conn, project.id, title="Old")

    renamed = threads_module.rename(conn, t.id, title="New")

    assert renamed.title == "New"
    assert threads_module.get(conn, t.id).title == "New"


def test_list_for_project_includes_system_prompt(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Be brief.")

    listed = threads_module.list_for_project(conn, project.id)

    assert listed[0].system_prompt == "Be brief."


def test_effective_system_prompt_chat_override_wins(conn, project):
    settings_module.update(conn, system_prompt="General.")
    t = threads_module.create(conn, project.id, title="Test")
    threads_module.set_system_prompt(conn, t.id, "Specific.")
    t = threads_module.get(conn, t.id)

    assert threads_module.effective_system_prompt(conn, t) == "Specific."


def test_effective_system_prompt_falls_back_to_the_general_value(conn, project):
    settings_module.update(conn, system_prompt="General.")
    t = threads_module.create(conn, project.id, title="Test")

    assert threads_module.effective_system_prompt(conn, t) == "General."


def test_effective_system_prompt_none_when_both_empty(conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    assert threads_module.effective_system_prompt(conn, t) is None


def test_trash_and_restore_message(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")
    assert m.deleted_at is None

    in_trash = threads_module.trash_message(conn, m.id)
    assert in_trash.deleted_at is not None

    restored = threads_module.restore_message(conn, m.id)
    assert restored.deleted_at is None


def test_list_messages_leaves_out_trash_by_default(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    visible = threads_module.add_message(conn, t.id, role="user", content="visible")
    hidden = threads_module.add_message(conn, t.id, role="user", content="hidden")
    threads_module.trash_message(conn, hidden.id)

    found = threads_module.list_messages(conn, t.id)

    assert [m.id for m in found] == [visible.id]


def test_list_messages_include_deleted_shows_all(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    visible = threads_module.add_message(conn, t.id, role="user", content="visible")
    hidden = threads_module.add_message(conn, t.id, role="user", content="hidden")
    threads_module.trash_message(conn, hidden.id)

    found = threads_module.list_messages(conn, t.id, include_deleted=True)

    assert {m.id for m in found} == {visible.id, hidden.id}


def test_delete_message_permanently_without_trash_raises(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")

    with pytest.raises(ValueError):
        threads_module.delete_message_permanently(conn, m.id)


def test_delete_message_permanently_removes_the_row(conn, project):
    t = threads_module.create(conn, project.id, title="Test")
    m = threads_module.add_message(conn, t.id, role="user", content="Hello")
    threads_module.trash_message(conn, m.id)

    threads_module.delete_message_permanently(conn, m.id)

    assert threads_module.list_messages(conn, t.id, include_deleted=True) == []


def test_trash_and_restore_thread(conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    in_trash = threads_module.trash(conn, t.id)
    assert in_trash.deleted_at is not None

    restored = threads_module.restore(conn, t.id)
    assert restored.deleted_at is None


def test_delete_thread_permanently_without_trash_raises(conn, project):
    t = threads_module.create(conn, project.id, title="Test")

    with pytest.raises(ValueError):
        threads_module.delete_permanently(conn, t.id)


def test_delete_thread_permanently_cascades_but_keeps_files(conn, project, storage):
    from assistant import jobs as jobs_module

    t = threads_module.create(conn, project.id, title="Test")
    threads_module.add_message(conn, t.id, role="user", content="Hello")
    job = jobs_module.create(conn, thread_id=t.id, project_id=project.id, goal_json='"Goal"')
    jobs_module.create_step(conn, job.id, ordinal=0, tool="x", arguments_json="{}")
    file = storage.new_file(project.id, path="", name="a.txt", content=b"1", origin="generated")
    jobs_module.add_artifact(conn, job.id, file.id, kind="file", title="A")

    threads_module.trash(conn, t.id)
    threads_module.delete_permanently(conn, t.id)

    assert threads_module.get(conn, t.id) is None
    assert conn.execute("SELECT * FROM messages WHERE thread_id = ?", (t.id,)).fetchall() == []
    assert conn.execute("SELECT * FROM jobs WHERE thread_id = ?", (t.id,)).fetchall() == []
    assert conn.execute("SELECT * FROM job_steps WHERE job_id = ?", (job.id,)).fetchall() == []
    assert conn.execute("SELECT * FROM artifacts WHERE job_id = ?", (job.id,)).fetchall() == []
    # the file itself stays -- it lives on in the project on its own
    assert storage.get_file(file.id) is not None
