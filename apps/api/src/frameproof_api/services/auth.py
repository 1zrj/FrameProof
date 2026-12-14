from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.auth import Session, User

_password_hasher = PasswordHash((Argon2Hasher(),))
# Precomputed dummy hash to equalize timing when a username does not exist
_DUMMY_HASH = _password_hasher.hash("frameproof-dummy-password-for-timing")


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _password_hasher.verify(password, password_hash)


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class AuthService:
    def __init__(self, db: AsyncSession, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()

    async def register(self, username: str, password: str, nickname: str = "") -> User:
        user = User(
            username=username.strip(),
            password_hash=hash_password(password),
            nickname=nickname.strip(),
            role="USER",
        )
        self.db.add(user)
        try:
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise AppError(409, "USERNAME_TAKEN", "Username is already registered.") from exc
        await self.db.refresh(user)
        return user

    async def login(self, username: str, password: str) -> tuple[str, Session, User]:
        now = datetime.now(UTC)
        stmt = select(User).where(User.username == username.strip())
        user = await self.db.scalar(stmt)

        if user is None:
            verify_password(password, _DUMMY_HASH)
            raise AppError(401, "INVALID_CREDENTIALS", "Invalid username or password.")

        if user.locked_until is not None and user.locked_until > now:
            raise AppError(
                429,
                "ACCOUNT_LOCKED",
                "Too many failed login attempts. Please try again later.",
            )

        if not verify_password(password, user.password_hash):
            user.failed_login_count += 1
            if user.failed_login_count >= self.settings.login_max_failures:
                user.locked_until = now + timedelta(minutes=self.settings.login_lock_minutes)
                await self.db.commit()
                raise AppError(
                    429,
                    "ACCOUNT_LOCKED",
                    "Too many failed login attempts. Please try again later.",
                )
            await self.db.commit()
            raise AppError(401, "INVALID_CREDENTIALS", "Invalid username or password.")

        user.failed_login_count = 0
        user.locked_until = None

        raw_token = secrets.token_urlsafe(32)
        expires_at = now + timedelta(hours=self.settings.session_ttl_hours)
        session = Session(
            user_id=user.id,
            token_hash=hash_session_token(raw_token),
            expires_at=expires_at,
        )
        self.db.add(session)
        await self.db.commit()
        await self.db.refresh(session)
        await self.db.refresh(user)
        return raw_token, session, user

    async def authenticate(self, raw_token: str) -> tuple[Session, User]:
        now = datetime.now(UTC)
        stmt = (
            select(Session)
            .options(joinedload(Session.user))
            .where(
                Session.token_hash == hash_session_token(raw_token),
                Session.expires_at > now,
            )
        )
        session = await self.db.scalar(stmt)
        if session is None or session.user is None:
            raise AppError(401, "UNAUTHORIZED", "Invalid or expired session token.")
        return session, session.user

    async def logout(self, session: Session) -> None:
        await self.db.execute(delete(Session).where(Session.id == session.id))
        await self.db.commit()
