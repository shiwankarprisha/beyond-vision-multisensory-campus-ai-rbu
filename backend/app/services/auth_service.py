"""Authentication, Email/Username login, and 3-stage OTP password recovery service.

NOTE: Local demo uses JSON-backed state under backend/runtime/state/ (ignored from Git).
Replace JSON persistence with a proper database (e.g. PostgreSQL/SQLAlchemy) before production.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Cookie, HTTPException, Request

from app.core.config import (
    AUTH_COOKIE_NAME,
    DEMO_OTP_MODE,
    DEMO_USER_EMAIL,
    DEMO_USER_PASSWORD_HASH,
    DEMO_USER_USERNAME,
    ENABLE_DEMO_AUTH,
    OTP_EXPIRY_SECONDS,
    OTP_MAX_ATTEMPTS,
    OTP_RESEND_COOLDOWN_SECONDS,
    RESET_TOKEN_EXPIRY_SECONDS,
    STATE_DIR,
)
from app.core.security import (
    decode_session_token,
    generate_numeric_otp,
    hash_password,
    hash_secret_token,
    verify_password,
    verify_secret_token,
)
from app.services.email_service import get_email_provider

_AUTH_LOCK = threading.Lock()
USERS_FILE = STATE_DIR / "auth_users.json"
OTP_FILE = STATE_DIR / "otp_challenges.json"

# Precomputed dummy bcrypt hash for timing equalization when an account does not exist
_DUMMY_BCRYPT_HASH = "$2b$12$UxN1gH6vKLgwp2RepxxkuezvLpUQh.p.333CgPJLfIw2Vjh/kOAd6"


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _ensure_demo_user_locked(users: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seed local demo account once if ENABLE_DEMO_AUTH is enabled."""
    if not ENABLE_DEMO_AUTH:
        return users
    has_demo = any(u.get("id") == "demo_user" for u in users)
    if not has_demo:
        users.append(
            {
                "id": "demo_user",
                "email": DEMO_USER_EMAIL,
                "username": DEMO_USER_USERNAME,
                "display_name": "Demo Campus Researcher",
                "role": "demo_admin",
                "is_demo": True,
                "password_hash": DEMO_USER_PASSWORD_HASH,
                "token_version": 1,
            }
        )
        _write_json(USERS_FILE, users)
    return users


def _load_users_locked() -> list[dict[str, Any]]:
    users = _read_json(USERS_FILE, [])
    return _ensure_demo_user_locked(users)


def _sanitize_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user["id"],
        "email": user["email"],
        "username": user["username"],
        "display_name": user.get("display_name", user["username"]),
        "role": user.get("role", "member"),
        "is_demo": bool(user.get("is_demo", False)),
    }


def _find_user_by_identifier(
    users: list[dict[str, Any]], identifier: str
) -> dict[str, Any] | None:
    """Resolve account unambiguously: '@' matches email only; otherwise username only."""
    norm = identifier.strip().lower()
    if not norm:
        return None
    if "@" in norm:
        matches = [u for u in users if u.get("email", "").lower() == norm]
    else:
        matches = [u for u in users if u.get("username", "").lower() == norm]
    if len(matches) != 1:
        return None
    user = matches[0]
    if user.get("is_demo") and not ENABLE_DEMO_AUTH:
        return None
    return user


def authenticate_user(identifier: str, password: str) -> tuple[dict[str, Any], int]:
    """Authenticate by email or username against bcrypt password hash."""
    with _AUTH_LOCK:
        users = _load_users_locked()
        user = _find_user_by_identifier(users, identifier)

    if user is None:
        # Run bcrypt check against dummy hash to prevent account-enumeration timing leaks
        verify_password(password, _DUMMY_BCRYPT_HASH)
        raise HTTPException(
            status_code=401,
            detail="Invalid email/username or password.",
        )

    if not verify_password(password, user.get("password_hash", "")):
        raise HTTPException(
            status_code=401,
            detail="Invalid email/username or password.",
        )
    return _sanitize_user(user), int(user.get("token_version", 1))


def get_user_from_session(token: str | None) -> dict[str, Any] | None:
    payload = decode_session_token(token or "")
    if not payload:
        return None
    with _AUTH_LOCK:
        users = _load_users_locked()
        user = next((u for u in users if u.get("id") == payload.get("sub")), None)
    if not user:
        return None
    if user.get("is_demo") and not ENABLE_DEMO_AUTH:
        return None
    if int(user.get("token_version", 1)) != int(payload.get("tv", -1)):
        return None
    return _sanitize_user(user)


def require_authenticated_user(
    request: Request,
    bv_session: str | None = Cookie(default=None, alias=AUTH_COOKIE_NAME),
) -> dict[str, Any]:
    """FastAPI dependency protecting authenticated dashboard and AI API routes."""
    token = bv_session
    if not token:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            token = auth_hdr[7:].strip()

    user = get_user_from_session(token)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in to access Beyond Vision.",
        )
    return user


def initiate_password_reset(email: str) -> dict[str, Any]:
    """Stage 1: Create hashed 6-digit OTP with 5-min expiry and 30s resend cooldown."""
    norm_email = email.strip().lower()
    now = time.time()
    neutral_msg = (
        "If an account matches that email, a verification process has been initiated."
    )

    with _AUTH_LOCK:
        users = _load_users_locked()
        user = next(
            (
                u
                for u in users
                if u.get("email", "").lower() == norm_email
                and not (u.get("is_demo") and not ENABLE_DEMO_AUTH)
            ),
            None,
        )
        challenges: dict[str, Any] = _read_json(OTP_FILE, {})
        existing = challenges.get(norm_email)

        if existing:
            elapsed = now - float(existing.get("last_sent_at", 0.0))
            if elapsed < OTP_RESEND_COOLDOWN_SECONDS:
                wait_s = max(1, int(round(OTP_RESEND_COOLDOWN_SECONDS - elapsed)))
                raise HTTPException(
                    status_code=429,
                    detail=f"Please wait {wait_s} second(s) before requesting another verification code.",
                )

        if not user:
            # Record cooldown timestamp even for unknown email to prevent timing/rate probing
            challenges[norm_email] = {"last_sent_at": now}
            _write_json(OTP_FILE, challenges)
            return {
                "message": neutral_msg,
                "demo_mode": DEMO_OTP_MODE,
                "demo_notice": (
                    "Demo mode: No actual email was sent. Verification codes are only issued for registered demo/local accounts."
                    if DEMO_OTP_MODE
                    else None
                ),
                "demo_otp": None,
                "expires_in_seconds": OTP_EXPIRY_SECONDS,
                "resend_cooldown_seconds": OTP_RESEND_COOLDOWN_SECONDS,
            }

        otp = generate_numeric_otp(6)
        challenges[norm_email] = {
            "account_id": user["id"],
            "otp_hash": hash_secret_token(otp),
            "expires_at": now + OTP_EXPIRY_SECONDS,
            "attempts": 0,
            "verified": False,
            "reset_token_hash": None,
            "reset_expires_at": 0.0,
            "reset_used": False,
            "last_sent_at": now,
        }
        _write_json(OTP_FILE, challenges)

    provider = get_email_provider()
    delivery = provider.send_otp(
        to_email=norm_email,
        otp=otp,
        expires_minutes=max(1, OTP_EXPIRY_SECONDS // 60),
    )

    resp: dict[str, Any] = {
        "message": neutral_msg,
        "demo_mode": bool(DEMO_OTP_MODE),
        "demo_notice": delivery.get("notice") if DEMO_OTP_MODE else None,
        "demo_otp": otp if DEMO_OTP_MODE else None,
        "expires_in_seconds": OTP_EXPIRY_SECONDS,
        "resend_cooldown_seconds": OTP_RESEND_COOLDOWN_SECONDS,
    }
    return resp


def verify_otp_code(email: str, otp: str) -> dict[str, Any]:
    """Stage 2: Verify 6-digit OTP hash, enforce expiry & attempt limits, issue single-use reset token."""
    norm_email = email.strip().lower()
    norm_otp = otp.strip()
    now = time.time()

    with _AUTH_LOCK:
        challenges: dict[str, Any] = _read_json(OTP_FILE, {})
        ch = challenges.get(norm_email)
        if not ch or not ch.get("otp_hash"):
            raise HTTPException(
                status_code=400,
                detail="Invalid or expired verification code.",
            )

        if now > float(ch.get("expires_at", 0.0)):
            raise HTTPException(
                status_code=400,
                detail="Verification code has expired. Please request a new code.",
            )

        attempts = int(ch.get("attempts", 0))
        if attempts >= OTP_MAX_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many failed verification attempts. Please request a new code.",
            )

        if not verify_secret_token(norm_otp, ch["otp_hash"]):
            attempts += 1
            ch["attempts"] = attempts
            challenges[norm_email] = ch
            _write_json(OTP_FILE, challenges)
            if attempts >= OTP_MAX_ATTEMPTS:
                raise HTTPException(
                    status_code=429,
                    detail="Too many failed verification attempts. Please request a new code.",
                )
            remaining = OTP_MAX_ATTEMPTS - attempts
            raise HTTPException(
                status_code=400,
                detail=f"Invalid verification code. {remaining} attempt(s) remaining.",
            )

        reset_token = secrets.token_urlsafe(32)
        ch["verified"] = True
        ch["reset_token_hash"] = hash_secret_token(reset_token)
        ch["reset_expires_at"] = now + RESET_TOKEN_EXPIRY_SECONDS
        ch["reset_used"] = False
        # Invalidate OTP hash immediately once verified so OTP cannot be replayed
        ch["otp_hash"] = ""
        challenges[norm_email] = ch
        _write_json(OTP_FILE, challenges)

    return {
        "verified": True,
        "message": "Verification code confirmed. You may now set a new password.",
        "reset_token": reset_token,
        "expires_in_seconds": RESET_TOKEN_EXPIRY_SECONDS,
    }


def _validate_password_strength(pw: str) -> None:
    if len(pw) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters long.")
    if not any(c.isupper() for c in pw):
        raise HTTPException(status_code=400, detail="Password must include at least one uppercase letter.")
    if not any(c.islower() for c in pw):
        raise HTTPException(status_code=400, detail="Password must include at least one lowercase letter.")
    if not any(c.isdigit() for c in pw):
        raise HTTPException(status_code=400, detail="Password must include at least one number.")
    if not any(not c.isalnum() for c in pw):
        raise HTTPException(status_code=400, detail="Password must include at least one special character.")


def reset_user_password(
    email: str,
    reset_token: str,
    new_password: str,
    confirm_password: str,
) -> dict[str, Any]:
    """Stage 3: Verify single-use reset token, update bcrypt hash, invalidate all active sessions."""
    norm_email = email.strip().lower()
    if new_password != confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match.")
    _validate_password_strength(new_password)

    now = time.time()
    with _AUTH_LOCK:
        challenges: dict[str, Any] = _read_json(OTP_FILE, {})
        ch = challenges.get(norm_email)
        if (
            not ch
            or not ch.get("verified")
            or ch.get("reset_used")
            or now > float(ch.get("reset_expires_at", 0.0))
            or not verify_secret_token(reset_token, ch.get("reset_token_hash") or "")
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid, expired, or already used password reset token.",
            )

        users = _load_users_locked()
        user = next((u for u in users if u.get("id") == ch.get("account_id")), None)
        if not user:
            raise HTTPException(status_code=400, detail="Account could not be updated.")

        user["password_hash"] = hash_password(new_password)
        user["token_version"] = int(user.get("token_version", 1)) + 1
        _write_json(USERS_FILE, users)

        ch["reset_used"] = True
        ch["reset_token_hash"] = ""
        challenges[norm_email] = ch
        _write_json(OTP_FILE, challenges)

    return {
        "reset": True,
        "message": "Your password has been updated and all previous sessions were signed out.",
    }
