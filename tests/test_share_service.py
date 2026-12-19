"""Offline token checks using a different temporary signing key per test."""

import secrets
from time import time
from uuid import uuid4

import jwt
import pytest

from share_service import generate_share_token, validate_share_token


@pytest.fixture
def key(monkeypatch):
    secret = secrets.token_urlsafe(48)
    monkeypatch.setenv("JWT_SECRET_KEY", secret)
    return secret


@pytest.fixture
def claims():
    now = int(time())
    return {"report_id": str(uuid4()), "scope": "report:read", "iat": now, "exp": now + 604800}


def test_round_trip(key):
    report_id = str(uuid4())
    before = int(time())
    token = generate_share_token(report_id)
    data = jwt.decode(token, key, algorithms=["HS256"])
    assert before <= data["iat"] <= int(time())
    assert data["exp"] - data["iat"] == 604800
    assert data["scope"] == "report:read"
    assert validate_share_token(token) == data["report_id"] == report_id


@pytest.mark.parametrize("offset", [-604801, 3600])
def test_expired_or_future_issue(key, claims, offset):
    claims["iat"] += offset
    claims["exp"] += offset
    with pytest.raises(jwt.InvalidTokenError):
        validate_share_token(jwt.encode(claims, key, algorithm="HS256"))


@pytest.mark.parametrize("field", ["report_id", "iat", "exp", "scope"])
def test_missing_claim(key, claims, field):
    del claims[field]
    with pytest.raises(jwt.InvalidTokenError):
        validate_share_token(jwt.encode(claims, key, algorithm="HS256"))


@pytest.mark.parametrize("change", [
    {"scope": "report:write"}, {"scope": ["report:read"]}, {"report_id": "not-a-uuid"},
    {"report_id": 123}, {"iat": "today"}, {"exp": 9999999999},
])
def test_invalid_signed_claims(key, claims, change):
    with pytest.raises(jwt.InvalidTokenError):
        validate_share_token(jwt.encode({**claims, **change}, key, algorithm="HS256"))


def test_tampering_and_wrong_algorithm(key, claims):
    token = generate_share_token(claims["report_id"])
    header, payload, signature = token.split(".")
    other = generate_share_token(str(uuid4())).split(".")[1]
    for invalid in ("", "invalid", "a.b.c", token + "=", f"{header}.{other}.{signature}",
                    jwt.encode(claims, secrets.token_urlsafe(32), algorithm="HS256"),
                    jwt.encode(claims, key, algorithm="HS512")):
        with pytest.raises(jwt.InvalidTokenError):
            validate_share_token(invalid)


def test_invalid_report_id(key):
    with pytest.raises(ValueError):
        generate_share_token("invalid")


@pytest.mark.parametrize("weak", [None, "", "short", " " * 40, "a" * 64])
def test_missing_or_weak_secret(key, monkeypatch, weak):
    report_id = str(uuid4())
    token = generate_share_token(report_id)
    if weak is None:
        monkeypatch.delenv("JWT_SECRET_KEY")
    else:
        monkeypatch.setenv("JWT_SECRET_KEY", weak)
    with pytest.raises(RuntimeError):
        generate_share_token(report_id)
    with pytest.raises(RuntimeError):
        validate_share_token(token)
