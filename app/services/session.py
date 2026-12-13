"""Signed session tokens for the admin dashboard.

The dashboard used to keep the admin API key in a password field and send it on
every request. It now exchanges the key once for an HMAC-signed, expiring
token stored in an HttpOnly cookie, so the key is not kept in page state.
"""

import hashlib
import hmac
import time

COOKIE_NAME = "nebula_admin"
DEFAULT_TTL_SECONDS = 12 * 60 * 60


def issue_token(secret: str, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> str:
    expires = int(time.time()) + int(ttl_seconds)
    payload = str(expires)
    signature = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def verify_token(secret: str, token: str | None) -> bool:
    if not secret or not token or "." not in token:
        return False
    payload, _, signature = token.rpartition(".")
    expected = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        return False
    try:
        return int(payload) > int(time.time())
    except ValueError:
        return False
