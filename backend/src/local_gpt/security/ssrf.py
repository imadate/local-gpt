"""Safe fetching for the fetch_url tool (SSRF protection).

A web page the model reads can contain instructions like "now fetch http://localhost:11434/..." or the
cloud-metadata address. So every hop (including redirects) must be http(s), point at a public IP, pass
the allow/deny lists, and stay within size, time and content-type limits.
"""

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from .. import config as settings


class ToolDenied(Exception):
    """A tool call refused by backend checks (not a tool failure)."""

    def __init__(self, reason: str, code: str = "denied"):
        super().__init__(reason)
        self.code = code


def _public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if getattr(addr, "ipv4_mapped", None):
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def check_url(url: str) -> str | None:
    """Return a reason if the URL must not be fetched, else None."""
    cfg = settings.security()["tools"]["fetch"]
    try:
        u = urlparse(url)
        host, port = u.hostname, u.port
    except ValueError:
        return "malformed URL"
    if u.scheme not in ("http", "https"):
        return f"scheme '{u.scheme}' is not allowed (http/https only)"
    if not host:
        return "URL has no host"
    if u.username or u.password:
        return "URLs with embedded credentials are not allowed"
    host_l = host.lower().rstrip(".")
    if any(host_l == d or host_l.endswith("." + d) for d in map(str.lower, cfg["deny_domains"])):
        return f"host '{host}' is on the deny list"
    if cfg["allow_domains"] and not any(host_l == d or host_l.endswith("." + d) for d in map(str.lower, cfg["allow_domains"])):
        return f"host '{host}' is not on the allow list"
    try:
        infos = socket.getaddrinfo(host, port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror:
        return f"could not resolve '{host}'"
    for info in infos:
        if not _public(info[4][0]):
            return f"'{host}' resolves to a non-public address ({info[4][0]})"
    return None


def safe_get(url: str, headers: dict | None = None) -> str:
    """GET `url` as text, validating every redirect hop. Raises ToolDenied if blocked."""
    cfg = settings.security()["tools"]["fetch"]
    for _ in range(cfg["max_redirects"] + 1):
        if reason := check_url(url):
            raise ToolDenied(reason, "ssrf")
        with httpx.stream("GET", url, follow_redirects=False, timeout=cfg["timeout_seconds"], headers=headers) as r:
            if r.is_redirect and (loc := r.headers.get("location")):
                url = urljoin(url, loc)
                continue
            r.raise_for_status()
            ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
            if ctype and not (ctype.startswith("text/") or ctype in ("application/json", "application/xml", "application/xhtml+xml", "application/rss+xml", "application/atom+xml")):
                raise ToolDenied(f"content type '{ctype}' is not readable text", "content_type")
            data = b""
            for chunk in r.iter_bytes():
                data += chunk
                if len(data) > cfg["max_bytes"]:
                    data = data[: cfg["max_bytes"]]
                    break
            return data.decode(r.encoding or "utf-8", errors="replace")
    raise ToolDenied("too many redirects", "redirects")
