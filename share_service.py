"""Seven-day, read-only report sharing tokens."""

import os
from time import time
from uuid import UUID

import jwt
from dotenv import load_dotenv

load_dotenv()

_LIFETIME = 7 * 24 * 60 * 60
_SCOPE = "report:read"


def _signing_key() -> str:
    key = os.getenv("JWT_SECRET_KEY", "").strip()
    # Reject short keys and obvious repeated-character placeholders.
    if len(key.encode()) < 32 or len(set(key)) < 8:
        raise RuntimeError("JWT_SECRET_KEY must be a strong, randomly generated secret")
    return key


def _report_id(value: str) -> str:
    if not isinstance(value, str) or str(UUID(value)) != value.lower():
        raise ValueError("Invalid report UUID")
    return value.lower()


def generate_share_token(report_id: str) -> str:
    now = int(time())
    return jwt.encode({
        "report_id": _report_id(report_id),
        "iat": now,
        "exp": now + _LIFETIME,
        "scope": _SCOPE,
    }, _signing_key(), algorithm="HS256")


def validate_share_token(token: str) -> str:
    key = _signing_key()
    try:
        if not isinstance(token, str) or "=" in token:
            raise ValueError
        claims = jwt.decode(
            token, key, algorithms=["HS256"],
            options={"require": ["report_id", "iat", "exp", "scope"]},
        )
        issued, expires = claims["iat"], claims["exp"]
        if (claims["scope"] != _SCOPE or type(issued) is not int or type(expires) is not int
                or expires - issued != _LIFETIME):
            raise ValueError
        return _report_id(claims["report_id"])
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        raise jwt.InvalidTokenError("Invalid or expired report share token") from None
