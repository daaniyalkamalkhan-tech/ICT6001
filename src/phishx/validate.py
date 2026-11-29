"""Input validation (FR1).

Checks that the pasted text looks like a web link before any feature is
built. Nothing here opens the link.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_HOST_LABEL = re.compile(r"^(?!-)[a-z0-9\-_]{1,63}(?<!-)$")
MAX_LENGTH = 2048


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    url: str = ""
    error: str = ""


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def validate_url(text: str) -> ValidationResult:
    """Return a cleaned URL, or a plain-English error for invalid input."""
    if text is None:
        return ValidationResult(False, error="Please paste a link.")
    s = str(text).strip()
    if not s:
        return ValidationResult(False, error="Please paste a link.")
    if len(s) > MAX_LENGTH:
        return ValidationResult(False, error="That link is too long to check.")
    if any(ch.isspace() for ch in s):
        return ValidationResult(False, error="A link cannot contain spaces.")
    if not _SCHEME.match(s):
        s = "http://" + s
    try:
        parts = urlsplit(s)
        port = parts.port  # raises ValueError on a bad port
    except ValueError:
        return ValidationResult(False, error="That does not look like a valid link.")
    if parts.scheme.lower() not in {"http", "https"}:
        return ValidationResult(False, error="Only web links (http or https) can be checked.")
    host = (parts.hostname or "").rstrip(".")
    if not host:
        return ValidationResult(False, error="That link has no website name.")
    if _is_ip(host):
        return ValidationResult(True, url=s)
    try:
        host = host.encode("idna").decode("ascii")  # non-Latin names -> xn-- form
    except UnicodeError:
        return ValidationResult(False, error="The website name contains characters that are not allowed.")
    labels = host.lower().split(".")
    if len(labels) < 2:
        return ValidationResult(False, error="That link has no website ending, such as .com.")
    if not all(_HOST_LABEL.match(label) for label in labels):
        return ValidationResult(False, error="The website name contains characters that are not allowed.")
    if labels[-1].isdigit():
        return ValidationResult(False, error="That does not look like a valid link.")
    if port is not None and not (0 < port < 65536):
        return ValidationResult(False, error="That link has an invalid port number.")
    return ValidationResult(True, url=s)
