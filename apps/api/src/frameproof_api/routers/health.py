from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db

router = APIRouter(tags=["ops"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, object]:
    try:
        await db.execute(text("SELECT 1"))
        ext = await db.scalar(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
        pgvector_ready = ext == "vector"
        if not pgvector_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {"status": "unavailable", "database": "up", "pgvector": False}
        return {"status": "ready", "database": "up", "pgvector": True}
    except Exception:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "unavailable", "database": "down", "pgvector": False}
