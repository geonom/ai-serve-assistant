import pytest

from assistant import settings as settings_module


def test_get_returns_defaults(conn):
    current = settings_module.get(conn)

    assert current.max_steps == 20
    assert current.plan_threshold == 5
    assert current.repeat_threshold == 3
    assert current.system_prompt == ""


def test_update_sets_all_values(conn):
    updated = settings_module.update(
        conn, max_steps=30, plan_threshold=8, repeat_threshold=4,
        system_prompt="Always answer in English.",
    )

    assert updated.max_steps == 30
    assert updated.plan_threshold == 8
    assert updated.repeat_threshold == 4
    assert updated.system_prompt == "Always answer in English."
    assert settings_module.get(conn) == updated


def test_partial_update_changes_only_the_given_field(conn):
    settings_module.update(conn, max_steps=15)

    current = settings_module.get(conn)
    assert current.max_steps == 15
    assert current.plan_threshold == 5  # unchanged
    assert current.repeat_threshold == 3  # unchanged
    assert current.system_prompt == ""  # unchanged


def test_partial_update_of_system_prompt_leaves_other_fields_unchanged(conn):
    settings_module.update(conn, system_prompt="Be brief.")

    current = settings_module.get(conn)
    assert current.system_prompt == "Be brief."
    assert current.max_steps == 20  # unchanged


def test_update_system_prompt_can_be_set_to_empty_string(conn):
    settings_module.update(conn, system_prompt="Set first.")

    settings_module.update(conn, system_prompt="")

    assert settings_module.get(conn).system_prompt == ""


def test_update_refuses_value_below_minimum(conn):
    with pytest.raises(ValueError):
        settings_module.update(conn, max_steps=-1)

    assert settings_module.get(conn).max_steps == 20  # unchanged


def test_update_refuses_value_above_maximum(conn):
    with pytest.raises(ValueError):
        settings_module.update(conn, plan_threshold=501)

    assert settings_module.get(conn).plan_threshold == 5  # unchanged


def test_update_is_atomic_when_second_value_is_invalid(conn):
    # When ONE value is invalid, the OTHER, valid value must not be written either -- no partial update.
    with pytest.raises(ValueError):
        settings_module.update(conn, max_steps=25, plan_threshold=-5)

    current = settings_module.get(conn)
    assert current.max_steps == 20
    assert current.plan_threshold == 5


def test_update_refuses_repeat_threshold_below_minimum(conn):
    with pytest.raises(ValueError):
        settings_module.update(conn, repeat_threshold=-1)

    assert settings_module.get(conn).repeat_threshold == 3  # unchanged
