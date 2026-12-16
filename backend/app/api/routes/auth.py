"""Authentication and 3-stage OTP password recovery API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from app.core.config import (
    AUTH_COOKIE_NAME,
    AUTH_COOKIE_SECURE,
    SESSION_DEFAULT_MAX_AGE,
    SESSION_REMEMBER_MAX_AGE,
)
from app.core.security import create_session_token
from app.core.state import log_activity
from app.models.schemas import (
    ForgotPasswordRequest,
    LoginRequest,
    ResetPasswordRequest,
    VerifyOtpRequest,
)
from app.services import auth_service
from app.utils.rate_limiter import SlidingWindowLimiter

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Dedicated sliding-window limiters for auth & recovery endpoints
login_limiter = SlidingWindowLimiter(max_requests=12, window_seconds=60)
otp_request_limiter = SlidingWindowLimiter(max_requests=6, window_seconds=60)
otp_verify_limiter = SlidingWindowLimiter(max_requests=10, window_seconds=60)


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/login")
def login(req: LoginRequest, request: Request, response: Response):
    login_limiter.check(_client_ip(request))
    user, token_version = auth_service.authenticate_user(req.identifier, req.password)
    ttl = SESSION_REMEMBER_MAX_AGE if req.remember_me else SESSION_DEFAULT_MAX_AGE
    token = create_session_token({**user, "token_version": token_version}, ttl_seconds=ttl)

    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=AUTH_COOKIE_SECURE,
        path="/",
        max_age=SESSION_REMEMBER_MAX_AGE if req.remember_me else None,
    )
    log_activity("auth", "login", f"Signed in as {user['username']} ({user['email']})")
    return {"authenticated": True, "user": user}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"logged_out": True}


@router.get("/me")
def me(user: dict = Depends(auth_service.require_authenticated_user)):
    return {"authenticated": True, "user": user}


@router.post("/forgot-password")
def forgot_password(req: ForgotPasswordRequest, request: Request):
    otp_request_limiter.check(_client_ip(request))
    return auth_service.initiate_password_reset(req.email)


@router.post("/verify-otp")
def verify_otp(req: VerifyOtpRequest, request: Request):
    otp_verify_limiter.check(_client_ip(request))
    return auth_service.verify_otp_code(req.email, req.otp)


@router.post("/reset-password")
def reset_password(req: ResetPasswordRequest, response: Response):
    res = auth_service.reset_user_password(
        email=req.email,
        reset_token=req.reset_token,
        new_password=req.new_password,
        confirm_password=req.confirm_password,
    )
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    log_activity("auth", "password_reset", f"Password reset completed for {req.email}")
    return res
