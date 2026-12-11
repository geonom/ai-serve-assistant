"""Who is using the assistant? Its owner -- at this machine, or through Tailscale Serve with the owner's login.
Nobody else (answer 401). Tests: tests/test_identity.py.

Rules (security-relevant):
- only a connection from loopback can be the owner (`LLAMA_SERVE_OWNER_SUB`, which ai-serve passes to the apps it
  starts; "owner" without it);
- Host must name this machine (an IP address, localhost, a name in `LLAMA_SERVE_LOCAL_HOSTS` -- ai-serve passes this
  machine's names and addresses) and an Origin must be one of those too. Otherwise any web page could act as the
  owner: one that points its own name at 127.0.0.1 (DNS rebinding: Host = its name) or one posting to the assistant
  (foreign Origin);
- Tailscale Serve also connects from loopback: with `Tailscale-User-Login` it is the owner only if that is
  `LLAMA_SERVE_OWNER_TAILSCALE_LOGIN`; with `Tailscale-Funnel-Request` (the internet) it is nobody. Serve sets these
  headers itself and strips copies a client sends;
- a request with a sign-in proxy's identity header (a name ending in `-Identity` or `-Jwt-Assertion`) is refused.
  Such a proxy forwards from loopback as well: ignoring the header would make every one of its visitors the owner.
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from typing import Mapping, Optional, Set
from urllib.parse import urlsplit

IDENTITY_HEADER_ENDINGS = ("-identity", "-jwt-assertion")


class Unauthenticated(Exception):
    """Nobody we know -- answer 401."""


@dataclass(frozen=True)
class Person:
    sub: str
    name: str
    email: Optional[str]
    via: str          # "local" (at this machine) | "tailscale" (owner via Serve)
    is_owner: bool


def _loopback(peer: Optional[str]) -> bool:
    try:
        ip = ipaddress.ip_address((peer or "").strip("[]"))
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _local_names() -> Set[str]:
    names = {"localhost"}
    for n in os.environ.get("LLAMA_SERVE_LOCAL_HOSTS", "").split(","):
        if n.strip():
            names.add(n.strip().lower())
    return names


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value.strip("[]"))
        return True
    except ValueError:
        return False


def _this_machine(headers: Mapping[str, str]) -> None:
    """Raise Unauthenticated unless Host and Origin (when present) name this machine (DNS rebinding,
    foreign pages)."""
    names = _local_names()
    host = _get(headers, "Host")
    if host:
        h = host.strip().lower()
        h = h[1:h.find("]")] if h.startswith("[") and "]" in h else (h.rsplit(":", 1)[0] if h.count(":") == 1 else h)
        if not _is_ip(h) and h not in names:
            raise Unauthenticated(f"unknown host name {h!r} (add it to LLAMA_SERVE_LOCAL_HOSTS if it is this machine)")
    origin = _get(headers, "Origin")
    if origin is not None:
        oh = (urlsplit(origin).hostname or "").lower() if origin != "null" else ""
        ok = bool(oh) and (oh in names or (_is_ip(oh) and ipaddress.ip_address(oh).is_loopback))
        if not ok:
            raise Unauthenticated(f"request from a foreign page (Origin {origin!r})")


def _get(headers: Mapping[str, str], name: str) -> Optional[str]:
    for k, v in headers.items():
        if k.lower() == name.lower():
            return v
    return None


def identify(headers: Mapping[str, str], peer: Optional[str], *, owner_sub: Optional[str] = None) -> Person:
    if any(k.lower().endswith(IDENTITY_HEADER_ENDINGS) for k in headers):
        raise Unauthenticated("signing in through a proxy isn't supported -- refused rather than taken for the owner")
    if not _loopback(peer):
        raise Unauthenticated("no identity")
    _this_machine(headers)
    owner = owner_sub or os.environ.get("LLAMA_SERVE_OWNER_SUB") or "owner"
    if _get(headers, "Tailscale-Funnel-Request") is not None:
        raise Unauthenticated("from the internet")
    ts_login = _get(headers, "Tailscale-User-Login")
    if ts_login is not None:
        owner_login = os.environ.get("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN")
        if not owner_login or ts_login != owner_login:
            raise Unauthenticated("tailnet user who is not the owner")
        return Person(sub=owner, name="", email=None, via="tailscale", is_owner=True)
    return Person(sub=owner, name="", email=None, via="local", is_owner=True)
