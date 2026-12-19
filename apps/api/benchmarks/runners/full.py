"""Opt-in live model calls against a disposable pgvector instance."""

import asyncio
import os
import secrets
import subprocess
from collections import Counter
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

import httpx
from openai import AsyncOpenAI
from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from benchmarks.metrics.retrieval import K
from benchmarks.runners.local import Video
from frameproof_api.config import Settings, get_settings
from frameproof_api.db import Base
from frameproof_api.models import MediaFile, User
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.retrieval import HybridRetrievalService, OpenAIEmbeddingClient

IMAGE = "pgvector/pgvector:pg17"


@asynccontextmanager
async def temporary_database():
    """Never use DATABASE_URL. Only stop the specific container started here."""
    password = secrets.token_urlsafe(32)
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "-d",
            "--tmpfs",
            "/var/lib/postgresql/data",
            "-p",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_PASSWORD",
            "-e",
            "POSTGRES_DB=benchmark",
            IMAGE,
        ],
        env={**os.environ, "POSTGRES_PASSWORD": password},
        text=True,
    ).strip()
    try:
        port = subprocess.check_output(["docker", "port", container, "5432/tcp"], text=True)
        url = URL.create(
            "postgresql+asyncpg",
            username="postgres",
            password=password,
            host="127.0.0.1",
            port=int(port.strip().split(":")[-1]),
            database="benchmark",
        )
        for _ in range(40):
            ready = subprocess.run(
                [
                    "docker",
                    "exec",
                    container,
                    "pg_isready",
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    "-d",
                    "benchmark",
                ],
                capture_output=True,
            )
            if not ready.returncode:
                break
            await asyncio.sleep(0.5)
        else:
            raise RuntimeError("temporary pgvector instance did not start")
        engine = create_async_engine(url)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                await conn.run_sync(Base.metadata.create_all)
                await conn.execute(
                    text(
                        "CREATE INDEX benchmark_hnsw ON video_chunks USING hnsw "
                        "(embedding vector_cosine_ops) WHERE embedding IS NOT NULL"
                    )
                )
            yield engine
        finally:
            await engine.dispose()
    finally:
        subprocess.run(["docker", "stop", "-t", "2", container], check=True, capture_output=True)


@asynccontextmanager
async def provider(settings: Settings, usage: Counter):
    # Only retain counts, never request headers, prompts or response text.
    async def account(response: httpx.Response):
        await response.aread()
        kind = "embedding" if response.request.url.path.endswith("/embeddings") else "chat"
        usage[f"{kind}_requests"] += 1
        if response.is_success:
            tokens = response.json().get("usage") or {}
            usage[f"{kind}_tokens"] += tokens.get("total_tokens") or 0
            if not tokens.get("total_tokens"):
                usage["missing_usage"] += 1
        else:
            usage[f"http_{response.status_code}"] += 1

    async with AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        http_client=httpx.AsyncClient(event_hooks={"response": [account]}),
        timeout=settings.retrieval_model_timeout_seconds,
        max_retries=0,
    ) as client:
        yield client


def complete(trace: dict) -> bool:
    return (
        not trace["degraded"]
        and trace["reranker"] == "model"
        and trace["rewrite_count"] > 0
        and trace["query_count"] > 1
        and trace["dense_queries"] == trace["query_count"]
        and trace["dense_hits"] > 0
    )


class FullRetrieval:
    def __init__(self, engine, settings: Settings):
        self.engine = engine
        self.settings = settings
        self.usage = Counter()
        self.indexes = {}
        self.limit = asyncio.Semaphore(3)

    def config(self):
        return {
            "embedding": self.settings.embedding_model,
            "llm": self.settings.llm_model,
            "embedding_dim": self.settings.embedding_dim,
            "query_limit": self.settings.retrieval_query_limit,
            "candidate_limit": self.settings.retrieval_candidate_limit,
            "rerank_limit": self.settings.retrieval_rerank_limit,
            "mmr_weight": self.settings.retrieval_mmr_weight,
            "timeout_seconds": self.settings.retrieval_model_timeout_seconds,
            "cache": "temporary pgvector, extractive summaries and window vectors prebuilt",
            "database_image": IMAGE,
            "indexing": self.indexes,
            "usage": dict(self.usage),
            "tokens": self.usage["embedding_tokens"] + self.usage["chat_tokens"],
            "cost_usd": None,
        }

    def service(self, db, client):
        return HybridRetrievalService(
            db,
            settings=self.settings,
            embedder=OpenAIEmbeddingClient(self.settings, client=client),
            model=OpenAICompatibleLlmClient(self.settings, client=client),
        )

    async def index(self, vid: str, video: Video):
        async with self.limit:
            start = perf_counter()
            media_id = video.segments[0].media_id
            user_id = uuid4()
            usage = Counter()
            async with AsyncSession(self.engine, expire_on_commit=False) as db:
                db.add(User(id=user_id, username=user_id.hex, password_hash="disabled"))
                await db.flush()
                db.add(MediaFile(id=media_id, user_id=user_id, filename=vid, storage_key=vid))
                await db.flush()
                db.add_all(video.segments)
                await db.commit()
                async with provider(self.settings, usage) as client:
                    for _ in range(2):
                        chunks = await self.service(db, client).ensure_chunks(
                            media_id, video.segments
                        )
                        if len(chunks) == len(video.chunks) and all(
                            c.embedding is not None for c in chunks
                        ):
                            break
                        await asyncio.sleep(1)
                    else:
                        raise RuntimeError(f"missing window embeddings for {vid}: {dict(usage)}")
            self.usage.update(usage)
            self.indexes[vid] = {
                "windows": len(chunks),
                "usage": dict(usage),
                "elapsed_ms": round((perf_counter() - start) * 1000, 2),
            }
            print(f"indexed {vid}: {len(chunks)} vectors", flush=True)

    async def search(self, video: Video, question: str):
        usage = Counter()
        attempts = []
        async with (
            AsyncSession(self.engine, expire_on_commit=False) as db,
            provider(self.settings, usage) as client,
        ):
            for attempt in range(2):
                service = self.service(db, client)
                hits = await service.search_evidence(video.segments[0].media_id, question, limit=K)
                trace = service.trace
                if complete(trace):
                    break
                attempts.append(trace.copy())
                if attempt == 0:
                    await asyncio.sleep(1)
        self.usage.update(usage)
        trace["full_path"] = complete(trace)
        trace["usage"] = dict(usage)
        trace["retried"] = attempts[:attempt]
        return [
            {
                "rank": i,
                **video.intervals[h.start_ms].model_dump(),
                "source": video.source,
                "score": h.score,
            }
            for i, h in enumerate(hits, 1)
        ], trace


@asynccontextmanager
async def live_retrieval():
    settings = get_settings()
    if (
        not settings.llm_api_key
        or settings.embedding_dim != 1024
        or settings.retrieval_query_limit < 2
    ):
        raise ValueError(
            "full retrieval needs an API key, 1024-dimensional vectors and query_limit >= 2"
        )
    # Avoid classifying the provider's response time as a lexical retrieval run.
    settings = settings.model_copy(
        update={
            "retrieval_use_llm": True,
            "retrieval_strategy": "full",
            "retrieval_model_timeout_seconds": max(60, settings.retrieval_model_timeout_seconds),
        }
    )
    async with temporary_database() as engine:
        yield FullRetrieval(engine, settings)
