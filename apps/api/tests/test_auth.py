from __future__ import annotations

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from frameproof_api.db import get_session_factory
from frameproof_api.models.auth import Session, User


@pytest.mark.asyncio
async def test_health_and_ready(client: AsyncClient) -> None:
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "database": "up", "pgvector": True}


@pytest.mark.asyncio
async def test_register_validation_and_duplicate(
    client: AsyncClient, strong_password: str
) -> None:
    bad_user = await client.post(
        "/api/auth/register",
        json={"username": "a", "password": strong_password},
    )
    assert bad_user.status_code == 422

    short_pw = await client.post(
        "/api/auth/register",
        json={"username": "alice_01", "password": "123"},
    )
    assert short_pw.status_code == 422

    created = await client.post(
        "/api/auth/register",
        json={"username": "alice_01", "password": strong_password, "nickname": "Alice"},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["username"] == "alice_01"
    assert body["nickname"] == "Alice"
    assert body["role"] == "USER"
    assert "password" not in body
    assert "password_hash" not in body

    duplicate = await client.post(
        "/api/auth/register",
        json={"username": "alice_01", "password": strong_password},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "USERNAME_TAKEN"


@pytest.mark.asyncio
async def test_login_me_and_logout_lifecycle(
    client: AsyncClient, strong_password: str
) -> None:
    reg = await client.post(
        "/api/auth/register",
        json={"username": "bob_dev", "password": strong_password},
    )
    assert reg.status_code == 201

    login = await client.post(
        "/api/auth/login",
        json={"username": "bob_dev", "password": strong_password},
    )
    assert login.status_code == 200
    data = login.json()
    token = data["token"]
    assert len(token) >= 32
    assert data["user"]["username"] == "bob_dev"

    # Verify DB stores Argon2id hash & SHA-256 token_hash (never plaintext)
    async with get_session_factory()() as db:
        user = await db.scalar(select(User).where(User.username == "bob_dev"))
        assert user is not None
        assert user.password_hash.startswith("$argon2")
        sess = await db.scalar(select(Session).where(Session.user_id == user.id))
        assert sess is not None
        assert sess.token_hash != token
        assert len(sess.token_hash) == 64

    headers = {"Authorization": f"Bearer {token}"}
    me = await client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "bob_dev"

    logout = await client.post("/api/auth/logout", headers=headers)
    assert logout.status_code == 204

    after_logout = await client.get("/api/auth/me", headers=headers)
    assert after_logout.status_code == 401
    assert after_logout.json()["code"] == "UNAUTHORIZED"


@pytest.mark.asyncio
async def test_missing_or_invalid_token_returns_401(client: AsyncClient) -> None:
    missing = await client.get("/api/auth/me")
    assert missing.status_code == 401

    bad = await client.get("/api/auth/me", headers={"Authorization": "Bearer fake-token"})
    assert bad.status_code == 401


@pytest.mark.asyncio
async def test_login_lockout_after_eight_failures(
    client: AsyncClient, strong_password: str
) -> None:
    await client.post(
        "/api/auth/register",
        json={"username": "charlie", "password": strong_password},
    )

    for _ in range(7):
        resp = await client.post(
            "/api/auth/login",
            json={"username": "charlie", "password": "wrong-password"},
        )
        assert resp.status_code == 401
        assert resp.json()["code"] == "INVALID_CREDENTIALS"

    # 8th failure locks account
    eighth = await client.post(
        "/api/auth/login",
        json={"username": "charlie", "password": "wrong-password"},
    )
    assert eighth.status_code == 429
    assert eighth.json()["code"] == "ACCOUNT_LOCKED"

    # Even the correct password is rejected while locked
    while_locked = await client.post(
        "/api/auth/login",
        json={"username": "charlie", "password": strong_password},
    )
    assert while_locked.status_code == 429
    assert while_locked.json()["code"] == "ACCOUNT_LOCKED"
