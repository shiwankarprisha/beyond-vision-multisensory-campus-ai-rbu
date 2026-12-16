"""Cryptographic helpers: bcrypt password hashing, OTPs, HMAC tokens, and session cookies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

import bcrypt

from app.core.config import get_auth_secret


def hash_password(plain_password: str) -> str:
    """Hash a password using adaptive bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def generate_numeric_otp(length: int = 6) -> str:
    """Generate a cryptographically random N-digit OTP string."""
    upper = 10 ** length
    return f"{secrets.randbelow(upper):0{length}d}"


def hash_secret_token(raw_value: str) -> str:
    """Keyed HMAC-SHA256 hash for OTP codes and single-use reset tokens."""
    secret = get_auth_secret().encode("utf-8")
    return hmac.new(secret, raw_value.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_secret_token(raw_value: str, expected_hash: str) -> bool:
    """Constant-time verification of an OTP code or reset token against its HMAC hash."""
    if not raw_value or not expected_hash:
        return False
    computed = hash_secret_token(raw_value)
    return hmac.compare_digest(computed, expected_hash)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def create_session_token(user: dict[str, Any], ttl_seconds: int) -> str:
    """Sign a stateless session payload containing user identity and token_version."""
    now = int(time.time())
    payload = {
        "sub": user["id"],
        "email": user["email"],
        "username": user["username"],
        "tv": int(user.get("token_version", 1)),
        "iat": now,
        "exp": now + ttl_seconds,
    }
    raw_payload = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = _b64url_encode(raw_payload)
    sig = hmac.new(
        get_auth_secret().encode("utf-8"),
        b64_payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{b64_payload}.{sig}"


def decode_session_token(token: str) -> dict[str, Any] | None:
    """Verify signature and expiration of a session token."""
    if not token or "." not in token:
        return None
    try:
        b64_payload, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(
            get_auth_secret().encode("utf-8"),
            b64_payload.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(_b64url_decode(b64_payload).decode("utf-8"))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        return payload
    except Exception:
        return None
