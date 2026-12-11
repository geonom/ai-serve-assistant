import zlib

import pytest

from assistant import projects


def test_create_makes_a_project_with_id(conn):
    p = projects.create(conn, name="Workshop planning", kind="shared")

    assert p.id
    assert p.name == "Workshop planning"
    assert p.kind == "shared"
    assert p.archived_at is None


def test_create_stores_created_at(conn):
    p = projects.create(conn, name="Finances", kind="personal")

    assert p.created_at


def test_get_finds_a_created_project(conn):
    created = projects.create(conn, name="Workshops", kind="shared")

    read = projects.get(conn, created.id)

    assert read == created


def test_get_unknown_id_returns_none(conn):
    assert projects.get(conn, "does-not-exist") is None


def test_create_refuses_an_unknown_kind(conn):
    with pytest.raises(ValueError):
        projects.create(conn, name="Broken", kind="public")


def test_two_projects_may_have_the_same_name(conn):
    a = projects.create(conn, name="Notes", kind="personal")
    b = projects.create(conn, name="Notes", kind="personal")

    assert a.id != b.id


def test_all_returns_every_created_project(conn):
    a = projects.create(conn, name="A", kind="personal")
    b = projects.create(conn, name="B", kind="shared")

    listed = projects.all(conn)

    assert {p.id for p in listed} == {a.id, b.id}


def test_all_returns_empty_list_without_projects(conn):
    assert projects.all(conn) == []


def test_archive_sets_archived_at(conn):
    p = projects.create(conn, name="Old", kind="personal")

    archived = projects.archive(conn, p.id)

    assert archived.archived_at is not None


def test_restore_clears_archived_at(conn):
    p = projects.create(conn, name="Old", kind="personal")
    projects.archive(conn, p.id)

    restored = projects.restore(conn, p.id)

    assert restored.archived_at is None


def test_all_leaves_out_archived_by_default(conn):
    visible = projects.create(conn, name="Visible", kind="personal")
    hidden = projects.create(conn, name="Hidden", kind="personal")
    projects.archive(conn, hidden.id)

    found = projects.all(conn)

    assert [p.id for p in found] == [visible.id]


def test_all_include_archived_shows_all(conn):
    visible = projects.create(conn, name="Visible", kind="personal")
    hidden = projects.create(conn, name="Hidden", kind="personal")
    projects.archive(conn, hidden.id)

    found = projects.all(conn, include_archived=True)

    assert {p.id for p in found} == {visible.id, hidden.id}


def test_create_sets_description_to_none(conn):
    p = projects.create(conn, name="New", kind="personal")

    assert p.description is None


def test_rename_changes_the_name(conn):
    p = projects.create(conn, name="Old", kind="personal")

    renamed = projects.rename(conn, p.id, name="New")

    assert renamed.name == "New"
    assert projects.get(conn, p.id).name == "New"


def test_set_description_stores_text(conn):
    p = projects.create(conn, name="Project", kind="personal")

    updated = projects.set_description(conn, p.id, "What this is about.")

    assert updated.description == "What this is about."
    assert projects.get(conn, p.id).description == "What this is about."


def test_set_description_empty_text_stores_none(conn):
    p = projects.create(conn, name="Project", kind="personal")
    projects.set_description(conn, p.id, "Text")

    reset = projects.set_description(conn, p.id, "")

    assert reset.description is None


def test_color_is_none_when_not_set(conn):
    p = projects.create(conn, name="New", kind="personal")

    assert p.color is None


def test_set_color_stores_and_reads_back(conn):
    p = projects.create(conn, name="Project", kind="personal")

    updated = projects.set_color(conn, p.id, "#ff8800")

    assert updated.color == "#ff8800"
    assert projects.get(conn, p.id).color == "#ff8800"


def test_set_color_none_resets_it(conn):
    p = projects.create(conn, name="Project", kind="personal")
    projects.set_color(conn, p.id, "#ff8800")

    reset = projects.set_color(conn, p.id, None)

    assert reset.color is None


def test_effective_color_returns_the_set_color(conn):
    p = projects.create(conn, name="Project", kind="personal")
    p = projects.set_color(conn, p.id, "#123456")

    assert projects.effective_color(p) == "#123456"


def test_effective_color_always_returns_hex_even_without_a_set_color(conn):
    p = projects.create(conn, name="No colour", kind="personal")

    color = projects.effective_color(p)

    assert color.startswith("#")
    assert len(color) == 7


def test_effective_color_is_stable_across_two_calls(conn):
    p = projects.create(conn, name="Stable", kind="personal")

    assert projects.effective_color(p) == projects.effective_color(p)


def test_effective_color_is_stable_across_different_project_lists(conn):
    # The bug this guards against: an old position-in-list formula could give
    # a different colour depending on the order/subset of the list a project
    # appeared in.
    a = projects.create(conn, name="A", kind="personal")
    projects.create(conn, name="B", kind="personal")
    projects.create(conn, name="C", kind="personal")

    color_in_full_list = projects.effective_color(a)
    color_alone = projects.effective_color(projects.get(conn, a.id))

    assert color_in_full_list == color_alone


def test_effective_color_is_reproducible_across_processes(conn):
    # Guard against an accidental hash() instead of zlib.crc32 -- hash() is
    # salted per process (PYTHONHASHSEED), hence a hard-coded expected value
    # computed independently with zlib.crc32 instead of a mere round trip
    # (which would also pass with hash()).
    p = projects.Project(
        id="test-projekt-id-fest", name="X", kind="personal", created_at="x", archived_at=None,
    )

    assert projects.effective_color(p) == "#34aeb2"
    assert zlib.crc32(p.id.encode()) % 360 == 182


def test_contrast_color_picks_black_on_a_light_background():
    assert projects.contrast_color("#ffffff") == "#000000"


def test_contrast_color_picks_white_on_a_dark_background():
    assert projects.contrast_color("#000000") == "#ffffff"


def test_delete_permanently_without_archiving_raises(conn):
    p = projects.create(conn, name="Active", kind="personal")

    with pytest.raises(ValueError):
        projects.delete_permanently(conn, storage=None, project_id=p.id)


def test_delete_permanently_cascades(conn, storage):
    from assistant import threads as threads_module
    from assistant import users as users_module

    p = projects.create(conn, name="Gone for good", kind="shared")
    t = threads_module.create(conn, p.id, title="Chat")
    threads_module.add_message(conn, t.id, role="user", content="Hello")
    file = storage.new_file(p.id, path="", name="a.txt", content=b"1")
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    users_module.add_member(conn, p.id, u.id, role="editor")

    projects.archive(conn, p.id)
    projects.delete_permanently(conn, storage, p.id)

    assert projects.get(conn, p.id) is None
    assert threads_module.get(conn, t.id) is None
    with pytest.raises(KeyError):
        storage.get_file(file.id)
    members = conn.execute(
        "SELECT * FROM project_members WHERE project_id = ?", (p.id,)
    ).fetchall()
    assert members == []
