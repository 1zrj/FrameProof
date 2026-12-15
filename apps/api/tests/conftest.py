from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from frameproof_api.config import get_settings
from frameproof_api.db import dispose_db, get_engine
from frameproof_api.main import create_app
from frameproof_api.services.ratelimit import get_ai_rate_limiter


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _cleanup_engine() -> AsyncIterator[None]:
    yield
    await dispose_db()


@pytest_asyncio.fixture(autouse=True)
async def _clean_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("WORKER_ENABLED", "false")
    get_settings.cache_clear()
    get_ai_rate_limiter().reset()

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE TABLE upload_sessions, agent_feedback, follow_up_messages, "
                "video_chunks, analysis_jobs, video_segments, media_files, sessions, users CASCADE"
            )
        )
    yield
    get_ai_rate_limiter().reset()
    get_settings.cache_clear()


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def strong_password() -> str:
    return "FrameProof!2026"
