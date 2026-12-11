from assistant import activity as activity_module
from assistant import projects as projects_module
from assistant import users as users_module


def test_record_and_for_projects(conn, project):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    activity_module.record(
        conn, project_id=project.id, user=alice,
        kind="file_uploaded", text="Alice uploaded Report.pdf",
    )

    entries = activity_module.for_projects(conn, [project.id])

    assert len(entries) == 1
    e = entries[0]
    assert e.project_id == project.id
    assert e.user_id == alice.id
    assert e.display_name == "Alice"
    assert e.kind == "file_uploaded"
    assert e.text == "Alice uploaded Report.pdf"
    assert e.created_at


def test_record_with_admin_bypass_user_has_no_user_id(conn, project):
    admin = users_module.User(
        id="admin", tailscale_login=None, display_name="Admin",
        created_at="", deactivated_at=None, is_admin=True,
    )

    activity_module.record(
        conn, project_id=project.id, user=admin,
        kind="member_added", text="Admin added Bob",
    )

    entry = activity_module.for_projects(conn, [project.id])[0]
    assert entry.user_id is None
    assert entry.display_name == "Admin"


def test_record_with_target(conn, project):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    activity_module.record(
        conn, project_id=project.id, user=alice,
        kind="thread_created", text="Alice started a conversation",
        target_type="thread", target_id="t1",
    )

    entry = activity_module.for_projects(conn, [project.id])[0]
    assert entry.target_type == "thread"
    assert entry.target_id == "t1"


def test_for_projects_without_target_is_none(conn, project):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    activity_module.record(conn, project_id=project.id, user=alice, kind="x", text="x")

    entry = activity_module.for_projects(conn, [project.id])[0]
    assert entry.target_type is None
    assert entry.target_id is None


def test_for_projects_newest_first(conn, project):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    activity_module.record(conn, project_id=project.id, user=alice, kind="x", text="first")
    activity_module.record(conn, project_id=project.id, user=alice, kind="x", text="second")

    entries = activity_module.for_projects(conn, [project.id])

    assert [e.text for e in entries] == ["second", "first"]


def test_for_projects_only_the_given_projects(conn):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    own = projects_module.create(conn, name="Own", kind="personal")
    other = projects_module.create(conn, name="Other", kind="personal")
    activity_module.record(conn, project_id=own.id, user=alice, kind="x", text="own")
    activity_module.record(conn, project_id=other.id, user=alice, kind="x", text="other")

    entries = activity_module.for_projects(conn, [own.id])

    assert [e.text for e in entries] == ["own"]


def test_for_projects_empty_list_returns_empty_list(conn):
    assert activity_module.for_projects(conn, []) == []


def test_for_projects_limit(conn, project):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    for i in range(5):
        activity_module.record(conn, project_id=project.id, user=alice, kind="x", text=str(i))

    entries = activity_module.for_projects(conn, [project.id], limit=2)

    assert len(entries) == 2
    assert [e.text for e in entries] == ["4", "3"]
