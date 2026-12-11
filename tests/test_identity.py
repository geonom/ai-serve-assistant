"""Who is using the assistant (assistant/web/identity.py): its owner, at this machine or through Tailscale Serve --
nobody else. Security-relevant:
- only loopback counts, and Host/Origin must name this machine (DNS rebinding, foreign pages);
- Tailscale Serve also connects from loopback: with Tailscale-User-Login it is the owner only for the owner's login,
  a Funnel request (the internet) is nobody;
- a request carrying a sign-in proxy's identity header is refused, never taken for the owner: such a proxy forwards
  from loopback too, so ignoring the header would make every visitor the owner."""
import pytest

from assistant.web.identity import Unauthenticated, identify

LOCAL = {"Host": "127.0.0.1:8072"}


def test_at_this_machine_it_is_the_owner(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVE_OWNER_SUB", raising=False)
    p = identify(LOCAL, "127.0.0.1")
    assert p.is_owner and p.sub == "owner" and p.via == "local"
    assert identify({"Host": "localhost:8072"}, "::1").is_owner
    assert identify(LOCAL, "::ffff:127.0.0.1").is_owner


def test_the_owners_id_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVE_OWNER_SUB", "abc-123")
    assert identify(LOCAL, "127.0.0.1").sub == "abc-123"


@pytest.mark.parametrize("peer", ["192.168.1.20", "100.64.0.5", "8.8.8.8", None, "", "not-an-ip"])
def test_from_anywhere_else_nobody(peer):
    with pytest.raises(Unauthenticated):
        identify(LOCAL, peer)


@pytest.mark.parametrize("header", ["X-Proxy-Identity", "x-proxy-identity", "X-Example-Jwt-Assertion"])
def test_an_identity_header_is_refused_never_the_owner(header):
    with pytest.raises(Unauthenticated):
        identify({**LOCAL, header: "eyJhbGciOiJFUzI1NiJ9.e30.sig"}, "127.0.0.1")


def test_tailscale_serve_only_for_the_owners_login(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN", "me@example.org")
    assert identify({**LOCAL, "Tailscale-User-Login": "me@example.org"}, "127.0.0.1").via == "tailscale"
    with pytest.raises(Unauthenticated):
        identify({**LOCAL, "Tailscale-User-Login": "friend@example.org"}, "127.0.0.1")
    monkeypatch.delenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN")
    with pytest.raises(Unauthenticated):
        identify({**LOCAL, "Tailscale-User-Login": "me@example.org"}, "127.0.0.1")


def test_funnel_is_nobody():
    with pytest.raises(Unauthenticated):
        identify({**LOCAL, "Tailscale-Funnel-Request": "?1"}, "127.0.0.1")


def test_foreign_host_names_and_pages_are_refused(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVE_LOCAL_HOSTS", "mybox,mybox.tail1234.ts.net")
    assert identify({"Host": "mybox:8072"}, "127.0.0.1").is_owner
    for headers in ({"Host": "evil.example:8072"},                          # DNS rebinding
                    {**LOCAL, "Origin": "https://evil.example"},            # a foreign page posting here
                    {**LOCAL, "Origin": "null"}):
        with pytest.raises(Unauthenticated):
            identify(headers, "127.0.0.1")
    assert identify({**LOCAL, "Origin": "http://localhost:8072"}, "127.0.0.1").is_owner
