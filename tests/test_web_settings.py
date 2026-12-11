from assistant import settings as settings_module


async def test_get_shows_current_values(client):
    r = await client.get("/settings")

    assert r.status_code == 200
    assert 'value="20"' in r.text
    assert 'value="5"' in r.text
    assert 'value="3"' in r.text


async def test_post_saves_and_shows_new_values(client, conn):
    r = await client.post(
        "/settings",
        data={
            "max_steps": 30, "plan_threshold": 8, "repeat_threshold": 4,
            "system_prompt": "Always answer very briefly.",
        },
    )

    assert r.status_code == 200
    assert 'value="30"' in r.text
    assert 'value="8"' in r.text
    assert 'value="4"' in r.text
    assert "Always answer very briefly." in r.text
    current = settings_module.get(conn)
    assert current.max_steps == 30
    assert current.plan_threshold == 8
    assert current.repeat_threshold == 4
    assert current.system_prompt == "Always answer very briefly."


async def test_post_with_invalid_value_gives_400_and_changes_nothing(client, conn):
    r = await client.post(
        "/settings",
        data={"max_steps": -1, "plan_threshold": 5, "repeat_threshold": 3},
    )

    assert r.status_code == 400
    # the attempted (invalid) input stays visible in the form
    assert 'value="-1"' in r.text
    current = settings_module.get(conn)
    assert current.max_steps == 20  # unchanged in the database


async def test_base_page_links_settings(client):
    r = await client.get("/")

    assert '/settings' in r.text
