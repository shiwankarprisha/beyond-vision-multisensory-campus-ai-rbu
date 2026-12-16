"""Central configuration and repository path resolution for Beyond Vision backend."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]

# Existing teammate module directories (read-only except runtime model outputs)
AUDIO_MODULE_DIR = REPO_ROOT / "BeyondVision_Audio_Module"
VIDEO_MODULE_DIR = REPO_ROOT / "BeyondVision_video_trained"
TEXT_MODULE_DIR = REPO_ROOT / "BeyondVision_Text_Trained"
SENSOR_MODULE_DIR = REPO_ROOT / "IoT sensor"
FRONTEND_DIR = REPO_ROOT / "BeyondVision_Frontend"

# Isolated runtime directories for uploads, extracted frames, and persisted state
RUNTIME_DIR = BACKEND_DIR / "runtime"
AUDIO_UPLOAD_DIR = RUNTIME_DIR / "audio_uploads"
AUDIO_PROCESSED_DIR = RUNTIME_DIR / "audio_processed"
VIDEO_UPLOAD_DIR = RUNTIME_DIR / "video_uploads"
YOLO_FRAMES_DIR = RUNTIME_DIR / "yolo_frames"
TEXT_UPLOAD_DIR = RUNTIME_DIR / "text_uploads"
TEXT_RUNTIME_INDEX_DIR = RUNTIME_DIR / "text_index"
SENSOR_UPLOAD_DIR = RUNTIME_DIR / "sensor_uploads"
STATE_DIR = RUNTIME_DIR / "state"

for _d in (
    AUDIO_UPLOAD_DIR,
    AUDIO_PROCESSED_DIR,
    VIDEO_UPLOAD_DIR,
    YOLO_FRAMES_DIR,
    TEXT_UPLOAD_DIR,
    TEXT_RUNTIME_INDEX_DIR,
    SENSOR_UPLOAD_DIR,
    STATE_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024

# Environment & Auth configuration
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
AUTH_COOKIE_NAME = "bv_session"
AUTH_COOKIE_SECURE = os.getenv("AUTH_COOKIE_SECURE", "false").strip().lower() == "true"
SESSION_DEFAULT_MAX_AGE = 60 * 60 * 8          # 8 hours (or session cookie when not remembered)
SESSION_REMEMBER_MAX_AGE = 60 * 60 * 24 * 7    # 7 days

ENABLE_DEMO_AUTH = os.getenv("ENABLE_DEMO_AUTH", "true").strip().lower() == "true"
DEMO_OTP_MODE = (
    os.getenv("DEMO_OTP_MODE", "true").strip().lower() == "true"
    and APP_ENV != "production"
)

DEMO_USER_EMAIL = os.getenv("DEMO_USER_EMAIL", "demo@beyondvision.ai").strip().lower()
DEMO_USER_USERNAME = os.getenv("DEMO_USER_USERNAME", "beyondvision").strip().lower()
# Pre-hashed bcrypt digest for local demo user (never plaintext in source)
DEMO_USER_PASSWORD_HASH = os.getenv(
    "DEMO_USER_PASSWORD_HASH",
    "$2b$12$UxN1gH6vKLgwp2RepxxkuezvLpUQh.p.333CgPJLfIw2Vjh/kOAd6",
).strip()

OTP_EXPIRY_SECONDS = int(os.getenv("OTP_EXPIRY_SECONDS", "300"))
OTP_MAX_ATTEMPTS = int(os.getenv("OTP_MAX_ATTEMPTS", "5"))
OTP_RESEND_COOLDOWN_SECONDS = int(os.getenv("OTP_RESEND_COOLDOWN_SECONDS", "30"))
RESET_TOKEN_EXPIRY_SECONDS = int(os.getenv("RESET_TOKEN_EXPIRY_SECONDS", "600"))


def get_auth_secret() -> str:
    """Return signing key from env, or generate a local-dev ephemeral/runtime secret."""
    env_secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret
    if APP_ENV == "production":
        raise RuntimeError("AUTH_SECRET_KEY must be set in production.")
    secret_file = STATE_DIR / ".auth_secret"
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated
