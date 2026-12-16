"""Email delivery abstraction for password recovery OTPs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.core.config import DEMO_OTP_MODE


class EmailDeliveryProvider(ABC):
    """Abstract interface so SMTP or a transactional provider can plug in later."""

    @abstractmethod
    def send_otp(self, to_email: str, otp: str, expires_minutes: int) -> dict[str, Any]:
        """Deliver (or simulate in dev mode) a verification OTP to to_email."""


class DemoEmailProvider(EmailDeliveryProvider):
    """Development-only simulator: never sends email and never logs OTPs in production."""

    def send_otp(self, to_email: str, otp: str, expires_minutes: int) -> dict[str, Any]:
        return {
            "sent": False,
            "demo_mode": True,
            "notice": (
                "Demo mode: No actual email was sent. "
                "Your development verification code is displayed for testing."
            ),
        }


class SMTPEmailProvider(EmailDeliveryProvider):
    """Placeholder for future SMTP / transactional email integration."""

    def send_otp(self, to_email: str, otp: str, expires_minutes: int) -> dict[str, Any]:
        raise NotImplementedError(
            "Production email provider is not configured. Configure SMTP settings before enabling."
        )


def get_email_provider() -> EmailDeliveryProvider:
    if DEMO_OTP_MODE:
        return DemoEmailProvider()
    return SMTPEmailProvider()
