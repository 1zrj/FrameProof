from __future__ import annotations

from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.errors import AppError
from frameproof_api.models.auth import Session, User
from frameproof_api.services.auth import AuthService

_bearer_scheme = HTTPBearer(auto_error=False)


async def get_auth_context(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> tuple[Session, User]:
    if credentials is None or not credentials.credentials:
        raise AppError(401, "UNAUTHORIZED", "Missing Bearer token.")
    return await AuthService(db).authenticate(credentials.credentials)


async def get_current_user(
    ctx: Annotated[tuple[Session, User], Depends(get_auth_context)],
) -> User:
    return ctx[1]


async def require_admin(
    user: Annotated[User, Depends(get_current_user)],
) -> User:
    if user.role != "ADMIN":
        raise AppError(403, "FORBIDDEN", "Administrator access required.")
    return user
