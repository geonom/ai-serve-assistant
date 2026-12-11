import pytest

from assistant import projects as projects_module
from assistant import users as users_module


def test_find_or_create_creates_new_user_and_personal_project(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    assert u.tailscale_login == "alice@example.com"
    assert u.display_name == "Alice"
    assert u.deactivated_at is None
    assert u.is_admin is False

    projects = users_module.projects_for_user(conn, u.id)
    assert len(projects) == 1
    assert users_module.is_owner(conn, u.id, projects[0].id)


def test_find_or_create_is_idempotent(conn):
    first = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    second = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    assert first.id == second.id
    assert len(users_module.projects_for_user(conn, first.id)) == 1


def test_is_member_without_membership(conn, project):
    u = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")

    assert not users_module.is_member(conn, u.id, project.id)
    assert not users_module.is_owner(conn, u.id, project.id)


def test_add_member_and_change_role(conn, project):
    u = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")

    users_module.add_member(conn, project.id, u.id, role="editor")
    assert users_module.is_member(conn, u.id, project.id)
    assert not users_module.is_owner(conn, u.id, project.id)

    users_module.add_member(conn, project.id, u.id, role="owner")
    assert users_module.is_owner(conn, u.id, project.id)


def test_add_member_unknown_role(conn, project):
    u = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")

    with pytest.raises(ValueError):
        users_module.add_member(conn, project.id, u.id, role="admin")


def test_remove_member(conn, project):
    u = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")
    users_module.add_member(conn, project.id, u.id, role="editor")

    users_module.remove_member(conn, project.id, u.id)

    assert not users_module.is_member(conn, u.id, project.id)


def test_list_members(conn, project):
    u = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")
    users_module.add_member(conn, project.id, u.id, role="editor")

    members = users_module.list_members(conn, project.id)

    assert len(members) == 1
    assert members[0]["display_name"] == "Bob"
    assert members[0]["role"] == "editor"


def test_projects_for_user_only_own_memberships(conn):
    alice = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    bob = users_module.find_or_create_for_tailscale_login(conn, "bob@example.com", "Bob")
    shared_project = projects_module.create(conn, name="Team", kind="shared")
    users_module.add_member(conn, shared_project.id, alice.id, role="owner")

    alice_projects = {p.id for p in users_module.projects_for_user(conn, alice.id)}
    bob_projects = {p.id for p in users_module.projects_for_user(conn, bob.id)}

    assert shared_project.id in alice_projects
    assert shared_project.id not in bob_projects


def test_get_dashboard_settings_returns_default_without_stored_rows(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    modules = users_module.get_dashboard_settings(conn, u.id)

    assert [m.module for m in modules] == ["activity", "projects", "tasks"]
    assert all(m.visible for m in modules)


def test_set_and_get_dashboard_settings(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    new_modules = [
        users_module.DashboardModule(module="projects", visible=True, position=0),
        users_module.DashboardModule(module="activity", visible=False, position=1),
        users_module.DashboardModule(module="tasks", visible=True, position=2),
    ]

    users_module.set_dashboard_settings(conn, u.id, new_modules)
    read = users_module.get_dashboard_settings(conn, u.id)

    assert [m.module for m in read] == ["projects", "activity", "tasks"]
    assert read[1].visible is False


def test_set_dashboard_settings_replaces_previous(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    users_module.set_dashboard_settings(conn, u.id, [
        users_module.DashboardModule(module="activity", visible=False, position=0),
    ])

    users_module.set_dashboard_settings(conn, u.id, [
        users_module.DashboardModule(module="activity", visible=True, position=0),
        users_module.DashboardModule(module="projects", visible=True, position=1),
    ])
    read = users_module.get_dashboard_settings(conn, u.id)

    assert len(read) == 2
    assert read[0].visible is True


def test_display_name_from_login_email():
    assert users_module.display_name_from_login("alice@example.com") == "Alice"


def test_display_name_from_login_with_dot_in_local_part():
    assert users_module.display_name_from_login("alice.mueller@example.com") == "Alice Mueller"


def test_display_name_from_login_with_hyphen_and_underscore():
    assert users_module.display_name_from_login("bob-jones_2@example.com") == "Bob Jones 2"


def test_display_name_from_login_without_domain_dot():
    assert users_module.display_name_from_login("jdoe@github") == "Jdoe"


def test_display_name_from_login_empty_local_part_falls_back_to_login():
    assert users_module.display_name_from_login("@example.com") == "@example.com"


def test_move_dashboard_module_up(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    users_module.move_dashboard_module(conn, u.id, "tasks", direction="up")

    order = [m.module for m in users_module.get_dashboard_settings(conn, u.id)]
    assert order == ["activity", "tasks", "projects"]


def test_move_dashboard_module_down(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    users_module.move_dashboard_module(conn, u.id, "activity", direction="down")

    order = [m.module for m in users_module.get_dashboard_settings(conn, u.id)]
    assert order == ["projects", "activity", "tasks"]


def test_move_dashboard_module_at_edge_stays_put(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    users_module.move_dashboard_module(conn, u.id, "activity", direction="up")

    order = [m.module for m in users_module.get_dashboard_settings(conn, u.id)]
    assert order == ["activity", "projects", "tasks"]


def test_set_display_name(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")

    updated = users_module.set_display_name(conn, u.id, "Alice Example")

    assert updated.display_name == "Alice Example"
    assert users_module.find_by_tailscale_login(conn, "alice@example.com").display_name == "Alice Example"


def test_finish_onboarding_sets_timestamp(conn):
    u = users_module.find_or_create_for_tailscale_login(conn, "alice@example.com", "Alice")
    assert u.onboarding_seen_at is None

    updated = users_module.finish_onboarding(conn, u.id)

    assert updated.onboarding_seen_at is not None
    assert users_module.find_by_tailscale_login(conn, "alice@example.com").onboarding_seen_at is not None
