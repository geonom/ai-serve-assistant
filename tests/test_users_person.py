"""Users from the identity (assistant/web/identity.py): a person is their stable id `sub` (the
owner's id on this machine). The first time, the owner takes over their earlier Tailscale account with its projects;
nobody else can take over an existing account."""
from assistant import users as users_module


def test_new_person_gets_account_and_personal_project(conn):
    anna = users_module.find_or_create_for_person(conn, "nc-anna", "Anna", is_owner=False, owner_login=None)
    assert anna.display_name == "Anna"
    assert len(users_module.projects_for_user(conn, anna.id)) == 1
    again = users_module.find_or_create_for_person(conn, "nc-anna", "Anna B.", is_owner=False, owner_login=None)
    assert again.id == anna.id


def test_owner_takes_over_their_earlier_tailscale_account(conn):
    old = users_module.find_or_create_for_tailscale_login(conn, "owner@github", "owner@github")
    projects_before = users_module.projects_for_user(conn, old.id)
    me = users_module.find_or_create_for_person(conn, "owner-sub", "", is_owner=True, owner_login="owner@github")
    assert me.id == old.id and users_module.projects_for_user(conn, me.id) == projects_before
    assert users_module.find_by_sub(conn, "owner-sub").id == old.id


def test_nobody_else_takes_over_an_existing_account(conn):
    old = users_module.find_or_create_for_tailscale_login(conn, "owner@github", "owner@github")
    stranger = users_module.find_or_create_for_person(conn, "owner@github", "x", is_owner=False, owner_login="owner@github")
    assert stranger.id != old.id
