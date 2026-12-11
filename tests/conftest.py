import pytest
from httpx import ASGITransport, AsyncClient

from assistant import db as db_module
from assistant import projects as projects_module
from assistant.llm import FakeLLM
from assistant.media_client import FakeMediaClient
from assistant.storage import Storage


@pytest.fixture
def base_path(tmp_path):
    (tmp_path / "projects").mkdir()
    return tmp_path


@pytest.fixture
def conn(base_path):
    connection = db_module.connect(base_path / "assistant.db")
    yield connection
    connection.close()


@pytest.fixture
def project(conn):
    return projects_module.create(conn, name="Test project", kind="personal")


@pytest.fixture
def storage(conn, base_path):
    return Storage(conn, base_path / "projects")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_media():
    return FakeMediaClient()


@pytest.fixture
def ctx(conn, storage, project, fake_media, fake_llm):
    import assistant.tools as tools_module  # registers every tool as a side effect

    return tools_module.Context(
        storage=storage, project_id=project.id, media=fake_media, conn=conn,
        embed_model="bge-m3-Q8_0.gguf", llm=fake_llm,
    )


@pytest.fixture
def app(conn, storage, fake_llm, fake_media):
    from assistant.web.app import create_app

    return create_app(conn, storage, fake_llm, fake_media, auth_mode="test_without_login")


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", follow_redirects=True) as c:
        yield c


@pytest.fixture
def unified_identity(monkeypatch):
    """Instead of the real identity check (tests/test_identity.py): the test header X-Test-Person (owner@test = the
    owner). This is about the assistant's mapping person -> account."""
    from assistant.web import auth
    from assistant.web.identity import Person, Unauthenticated

    def fake(headers, peer, **kw):
        who = {k.lower(): v for k, v in headers.items()}.get("x-test-person")
        if not who:
            raise Unauthenticated("no identity")
        return Person(sub=who, name=who, email=None, via="test", is_owner=who == "owner@test")
    monkeypatch.setattr(auth, "identify", fake)
