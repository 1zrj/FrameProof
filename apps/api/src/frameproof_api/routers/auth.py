from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.deps import get_auth_context, get_current_user
from frameproof_api.models.auth import Session, User
from frameproof_api.schemas.auth import AuthResponse, LoginRequest, RegisterRequest, UserOut
from frameproof_api.services.auth import AuthService

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> UserOut:
    user = await AuthService(db).register(
        username=payload.username,
        password=payload.password,
        nickname=payload.nickname,
    )
    return UserOut.model_validate(user)


@router.post("/login", response_model=AuthResponse)
async def login(
    payload: LoginRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AuthResponse:
    token, session, user = await AuthService(db).login(
        username=payload.username,
        password=payload.password,
    )
    return AuthResponse(
        token=token,
        expires_at=session.expires_at,
        user=UserOut.model_validate(user),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    ctx: Annotated[tuple[Session, User], Depends(get_auth_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    session, _ = ctx
    await AuthService(db).logout(session)


@router.get("/me", response_model=UserOut)
async def me(
    user: Annotated[User, Depends(get_current_user)],
) -> UserOut:
    return UserOut.model_validate(user)
