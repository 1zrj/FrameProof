from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from frameproof_api.config import get_settings
from frameproof_api.db import dispose_db
from frameproof_api.errors import AppError
from frameproof_api.routers import admin as admin_router
from frameproof_api.routers import analysis as analysis_router
from frameproof_api.routers import auth as auth_router
from frameproof_api.routers import health as health_router
from frameproof_api.routers import media as media_router
from frameproof_api.services.jobs import AnalysisWorker


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    worker: AnalysisWorker | None = None
    if settings.worker_enabled:
        worker = AnalysisWorker(settings=settings)
        worker.start()
    try:
        yield
    finally:
        if worker is not None:
            await worker.stop()
        await dispose_db()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="FrameProof API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "detail": exc.detail},
        )

    app.include_router(health_router.router)
    app.include_router(auth_router.router)
    app.include_router(media_router.router)
    app.include_router(analysis_router.router)
    app.include_router(admin_router.router)
    return app


app = create_app()
