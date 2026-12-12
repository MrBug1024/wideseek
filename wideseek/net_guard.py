"""SSRF guard for outbound fetches that are driven by untrusted input.

Every URL that originates from an API caller (``/v1/contents``, ``/v1/drilldown``,
``/v1/find_similar``, ``/v1/search/image`` image URLs, MCP ``read_webpage``, search-result
enrichment and subpage discovery) must pass through :func:`ensure_public_url` before the
HTTP client is allowed to touch it.  The guard:

* allows only ``http``/``https`` and rejects credentials embedded in the URL;
* rejects IP literals and hostnames that resolve to loopback, private, link-local,
  multicast, reserved or otherwise non-global addresses (IPv4-mapped IPv6 included);
* restricts destination ports to a configurable allowlist (default 80/443);
* re-validates every redirect hop instead of trusting ``follow_redirects``;
* verifies the peer address of the established connection when the transport exposes
  it, closing the DNS-rebinding window between resolution and connect.

Transparent proxies that use fake-IP DNS (Clash/Mihomo TUN and friends) map every public
hostname into a reserved range such as ``198.18.0.0/15``.  Such ranges can be declared in
``WIDESEEK_FETCH_TRUSTED_RESOLVER_CIDRS``; addresses inside them are accepted as
proxy-mapped public traffic, while loopback/private peers are still rejected.

Self-hosted intranet deployments can opt out with ``WIDESEEK_FETCH_ALLOW_PRIVATE_HOSTS=true``.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import time
from urllib.parse import urljoin, urlsplit

import httpx

from .config import get_settings

log = logging.getLogger("wideseek.net_guard")

ALLOWED_SCHEMES = frozenset({"http", "https"})
MAX_URL_LENGTH = 4096
MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "instance-data",
        "instance-data.ec2.internal",
    }
)
_BLOCKED_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal", ".home.arpa", ".lan", ".intranet")


class BlockedURLError(ValueError):
    """Raised when a URL is not allowed to be fetched (SSRF guard)."""


def is_public_ip(value: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast addresses."""
    ip = ipaddress.ip_address(value) if isinstance(value, str) else value
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_multicast or ip.is_unspecified:
        return False
    return ip.is_global


def trusted_resolver_networks() -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    """Ranges declared as fake-IP/proxy mappings by ``fetch_trusted_resolver_cidrs``."""
    try:
        raw = get_settings().fetch_trusted_resolver_cidrs or []
    except Exception:  # noqa: BLE001 - settings must never break a safety check
        return ()
    networks = []
    for item in raw:
        try:
            networks.append(ipaddress.ip_network(str(item).strip(), strict=False))
        except ValueError:
            log.warning("ignoring invalid fetch_trusted_resolver_cidrs entry: %r", item)
    return tuple(networks)


def is_trusted_resolver_ip(value: str, networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> bool:
    """True when ``value`` falls inside one of the configured fake-IP ranges."""
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return any(addr.version == net.version and addr in net for net in networks)


def check_url_static(url: str, *, allowed_ports: set[int] | None = None, allow_private: bool = False) -> str:
    """Cheap synchronous checks (no DNS): scheme, credentials, hostname, port, IP literals."""
    if not isinstance(url, str):
        raise BlockedURLError("URL must be a string")
    url = url.strip()
    if not url:
        raise BlockedURLError("URL is empty")
    if len(url) > MAX_URL_LENGTH:
        raise BlockedURLError("URL is too long")
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise BlockedURLError(f"unsupported URL scheme: {scheme or '(none)'}")
    if parts.username or parts.password:
        raise BlockedURLError("URLs with embedded credentials are not allowed")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise BlockedURLError("URL has no host")
    try:
        port = parts.port
    except ValueError as exc:
        raise BlockedURLError("URL has an invalid port") from exc
    if allow_private:
        return url
    ports = allowed_ports if allowed_ports is not None else {int(p) for p in (get_settings().fetch_allowed_ports or [])}
    if ports and port is not None and port not in ports:
        raise BlockedURLError(f"port {port} is not allowed")
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_SUFFIXES):
        raise BlockedURLError(f"host {host} is not allowed")
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return url
    if not is_public_ip(ip):
        raise BlockedURLError(f"IP address {host} is not a public address")
    return url


async def resolve_host_ips(host: str, port: int) -> list[str]:
    """Resolve a hostname to its unique IP addresses (module-level so tests can patch it)."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        addr = info[4][0]
        if isinstance(addr, str):
            addr = addr.split("%")[0]
            if addr and addr not in ips:
                ips.append(addr)
    return ips


async def ensure_public_url(url: str) -> str:
    """Validate ``url`` and raise :class:`BlockedURLError` unless it points at a public host."""
    s = get_settings()
    if s.fetch_allow_private_hosts:
        return check_url_static(url, allow_private=True)
    checked = check_url_static(url, allowed_ports={int(p) for p in (s.fetch_allowed_ports or [])})
    parts = urlsplit(checked)
    host = (parts.hostname or "").rstrip(".").lower()
    try:
        ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        log.debug("host %r is not an IP literal", host)
    else:
        return checked  # IP literal already validated by check_url_static
    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    try:
        addresses = await resolve_host_ips(host, port)
    except OSError as exc:
        raise BlockedURLError(f"host {host} could not be resolved") from exc
    if not addresses:
        raise BlockedURLError(f"host {host} did not resolve to any address")
    trusted = trusted_resolver_networks()
    for address in addresses:
        try:
            public = is_public_ip(address)
        except ValueError:
            public = False
        if not public and not is_trusted_resolver_ip(address, trusted):
            raise BlockedURLError(f"host {host} resolves to a non-public address")
    return checked


def peer_ip(response: httpx.Response) -> str | None:
    """Best-effort peer address of an already established connection (httpcore extension)."""
    stream = response.extensions.get("network_stream")
    if stream is None:
        return None
    try:
        addr = stream.get_extra_info("server_addr")
    except Exception:  # noqa: BLE001 - transport may not expose it
        return None
    if isinstance(addr, tuple) and addr:
        addr = addr[0]
    if isinstance(addr, bytes):
        addr = addr.decode("ascii", "ignore")
    if not isinstance(addr, str) or not addr:
        return None
    return addr.split("%")[0]


async def safe_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float | None = None,
    headers: dict | None = None,
    max_redirects: int = MAX_REDIRECTS,
    first_hop_validated: bool = False,
    follow_redirects: bool = True,
) -> httpx.Response:
    """GET ``url`` with per-hop SSRF validation and one overall deadline.

    ``first_hop_validated`` lets callers that already ran :func:`ensure_public_url` skip a
    duplicate DNS lookup for the first hop. Each followed redirect target is validated.
    With ``follow_redirects=False`` the checked first response is returned to the caller.
    """
    current = url
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    for hop in range(max_redirects + 1):
        if hop > 0 or not first_hop_validated:
            current = await ensure_public_url(current)
        kwargs: dict = {"headers": headers, "follow_redirects": False}
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise httpx.TimeoutException(f"timed out while fetching {current}")
            kwargs["timeout"] = remaining
        response = await client.get(current, **kwargs)
        location = response.headers.get("location")
        if follow_redirects and response.status_code in REDIRECT_STATUSES and location:
            target = urljoin(str(response.url), location)
            await response.aclose()
            if len(target) > MAX_URL_LENGTH:
                raise BlockedURLError("redirect target URL is too long")
            current = target
            continue
        address = peer_ip(response)
        if address is not None:
            try:
                public = is_public_ip(address)
            except ValueError:
                public = False
            if not public and not is_trusted_resolver_ip(address, trusted_resolver_networks()):
                await response.aclose()
                raise BlockedURLError("connection reached a non-public address")
        return response
    raise BlockedURLError(f"too many redirects (limit {max_redirects})")
