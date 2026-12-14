"""Unit tests for app.core.auth (password hashing and signed session tokens)."""

import base64
import json
import time

import pytest

from app.core.auth import hash_password, issue_token, verify_password, verify_token

SECRET = "test-secret-for-auth-module"


def _decode_payload(token: str) -> dict:
    payload_b64 = token.split(".")[0]
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))


def test_hash_roundtrip():
    stored = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", stored) is True


def test_hash_format_and_unique_salts():
    stored = hash_password("s3cret-password")
    algorithm, iterations, salt_hex, hash_hex = stored.split("$")
    assert algorithm == "pbkdf2_sha256"
    assert int(iterations) >= 200_000
    assert len(bytes.fromhex(salt_hex)) >= 16
    assert hash_hex
    # Per-user random salt: same password hashes differently each time.
    assert hash_password("s3cret-password") != stored


def test_verify_password_wrong_password():
    stored = hash_password("right-password")
    assert verify_password("wrong-password", stored) is False
    assert verify_password("right-password ", stored) is False


@pytest.mark.parametrize(
    "stored",
    ["", "not-a-hash", "pbkdf2_sha256$abc$zz$yy", "bcrypt$200000$00$00"],
)
def test_verify_password_malformed_stored(stored):
    assert verify_password("any-password", stored) is False


def test_token_roundtrip():
    before = int(time.time())
    token = issue_token("alice", "admin", SECRET)
    after = int(time.time())

    payload = verify_token(token, SECRET)
    assert payload is not None
    assert payload["sub"] == "alice"
    assert payload["role"] == "admin"
    assert before + 86400 <= payload["exp"] <= after + 86400
    assert _decode_payload(token) == payload


def test_token_developer_role_and_ttl():
    token = issue_token("bob", "developer", SECRET, ttl_seconds=60)
    payload = verify_token(token, SECRET)
    assert payload is not None
    assert payload["role"] == "developer"
    assert payload["exp"] - int(time.time()) <= 60


def test_token_tampered_signature():
    token = issue_token("alice", "admin", SECRET)
    payload_b64, signature_b64 = token.split(".")
    replacement = "A" if signature_b64[0] != "A" else "B"
    tampered = f"{payload_b64}.{replacement}{signature_b64[1:]}"
    assert verify_token(tampered, SECRET) is None


def test_token_tampered_payload():
    token = issue_token("alice", "admin", SECRET)
    payload_b64, signature_b64 = token.split(".")
    replacement = "A" if payload_b64[0] != "A" else "B"
    tampered = f"{replacement}{payload_b64[1:]}.{signature_b64}"
    assert verify_token(tampered, SECRET) is None


def test_token_wrong_secret():
    token = issue_token("alice", "admin", SECRET)
    assert verify_token(token, "a-different-secret") is None


def test_token_expired():
    token = issue_token("alice", "admin", SECRET, ttl_seconds=-1)
    assert verify_token(token, SECRET) is None


def test_token_expiry_boundary_with_now():
    token = issue_token("alice", "admin", SECRET, ttl_seconds=60)
    exp = _decode_payload(token)["exp"]
    assert verify_token(token, SECRET, now=exp - 1) is not None
    assert verify_token(token, SECRET, now=exp) is None
    assert verify_token(token, SECRET, now=exp + 3600) is None


@pytest.mark.parametrize("token", ["", "no-dot", "a.b.c", ".", "!!!.!!!"])
def test_token_malformed(token):
    assert verify_token(token, SECRET) is None


def test_issue_token_rejects_invalid_role():
    with pytest.raises(ValueError):
        issue_token("alice", "user", SECRET)
