"""Simple username/password authentication primitives (stdlib only).

Passwords are hashed with PBKDF2-HMAC-SHA256. Session tokens are compact
``payload.signature`` strings where the payload is base64url JSON and the
signature is base64url HMAC-SHA256 over the encoded payload.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
from datetime import UTC, datetime
from typing import Any, Literal

__all__ = [
    "ALLOWED_ROLES",
    "PBKDF2_ITERATIONS",
    "Role",
    "hash_password",
    "issue_token",
    "verify_password",
    "verify_token",
]

Role = Literal["admin", "developer"]

ALLOWED_ROLES: frozenset[str] = frozenset({"admin", "developer"})

PBKDF2_ITERATIONS = 200_000

_ALGORITHM = "pbkdf2_sha256"
_SALT_BYTES = 16
_B64URL_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


def hash_password(password: str) -> str:
    """Hash ``password`` as ``pbkdf2_sha256$iterations$salt_hex$hash_hex``."""
    if not isinstance(password, str):
        raise TypeError("password must be a string")
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"{_ALGORITHM}${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Return True iff ``password`` matches a string from :func:`hash_password`."""
    if not isinstance(password, str) or not isinstance(stored, str):
        return False
    try:
        algorithm, iterations_text, salt_hex, hash_hex = stored.split("$", 3)
        if algorithm != _ALGORITHM:
            return False
        iterations = int(iterations_text)
        if iterations <= 0:
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    if not salt or not expected:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, expected)


def issue_token(
    username: str,
    role: Role,
    secret: str | bytes,
    ttl_seconds: int = 86400,
) -> str:
    """Issue a signed session token for ``username`` expiring after ``ttl_seconds``."""
    if not isinstance(username, str) or not username:
        raise ValueError("username must be a non-empty string")
    if role not in ALLOWED_ROLES:
        raise ValueError(f"role must be one of {sorted(ALLOWED_ROLES)}")
    secret_bytes = _secret_bytes(secret)
    payload = {
        "sub": username,
        "role": role,
        "exp": int(time.time()) + int(ttl_seconds),
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = hmac.new(secret_bytes, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(signature)}"


def verify_token(
    token: str,
    secret: str | bytes,
    now: int | float | datetime | None = None,
) -> dict[str, Any] | None:
    """Return the token payload if its signature is valid and it has not expired."""
    if not isinstance(token, str) or not token:
        return None
    try:
        secret_bytes = _secret_bytes(secret)
    except TypeError:
        return None
    if not secret_bytes:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, signature_b64 = parts
    try:
        payload_bytes = _b64url_decode(payload_b64)
        signature = _b64url_decode(signature_b64)
    except ValueError:
        return None
    expected = hmac.new(secret_bytes, payload_b64.encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    sub = payload.get("sub")
    role = payload.get("role")
    exp = payload.get("exp")
    if not isinstance(sub, str) or not sub:
        return None
    if role not in ALLOWED_ROLES:
        return None
    if isinstance(exp, bool) or not isinstance(exp, int | float):
        return None
    if _now_timestamp(now) >= float(exp):
        return None
    return payload


def _secret_bytes(secret: str | bytes) -> bytes:
    """Encode a signing secret to bytes."""
    if isinstance(secret, str):
        return secret.encode("utf-8")
    if isinstance(secret, bytes | bytearray):
        return bytes(secret)
    raise TypeError("secret must be str or bytes")


def _now_timestamp(now: int | float | datetime | None) -> float:
    """Convert ``now`` (unix timestamp or datetime) to a unix timestamp."""
    if now is None:
        return time.time()
    if isinstance(now, datetime):
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        return now.timestamp()
    return float(now)


def _b64url_encode(data: bytes) -> str:
    """Encode bytes as base64url without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    """Decode unpadded base64url text, raising ValueError on invalid input."""
    if not text or any(char not in _B64URL_ALPHABET for char in text):
        raise ValueError("invalid base64url characters")
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))
