from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from frameproof_api.db import get_session_factory
from frameproof_api.main import create_app
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.rag import VideoChunk
from frameproof_api.routers.analysis import get_llm_client
from frameproof_api.schemas.analysis import (
    AgentPlan,
    AnalysisMode,
    AnalysisResultPayload,
    ConclusionItem,
    CriticFeedback,
    EvidenceItem,
    RouteModeResponse,
)
from frameproof_api.services.agent import LlmCallResult
from frameproof_api.services.agent.llm import SearchEvidenceFn
from frameproof_api.services.jobs import AnalysisWorker
from frameproof_api.services.retrieval import HybridRetrievalService


async def _register_login_and_upload_long_video(
    client: AsyncClient,
    username: str,
    password: str,
) -> tuple[dict[str, str], uuid.UUID]:
    reg = await client.post(
        "/api/auth/register",
        json={"username": username, "password": password},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )
    headers = {"Authorization": f"Bearer {login.json()['token']}"}
    up = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("long_course.mp4", b"long-video-bytes", "video/mp4")},
    )
    assert up.status_code == 201
    media_id = uuid.UUID(up.json()["id"])

    # Seed 8 minutes of segments across two 5-minute chunks
    async with get_session_factory()() as db:
        db.add_all(
            [
                VideoSegment(
                    media_id=media_id,
                    start_ms=0,
                    end_ms=60_000,
                    transcript="开场介绍系统架构，今天重点讲数据库索引和向量检索。",
                    ocr_texts=["Agenda: PostgreSQL & pgvector"],
                    evidence_frames=["f0.jpg"],
                ),
                VideoSegment(
                    media_id=media_id,
                    start_ms=360_000,  # minute 6 -> 2nd 5-min chunk
                    end_ms=420_000,
                    transcript="HNSW 索引支持近似最近邻余弦检索，大幅提升百万级向量查询速度。",
                    ocr_texts=["CREATE INDEX USING hnsw (embedding vector_cosine_ops)"],
                    evidence_frames=["f6.jpg"],
                ),
            ]
        )
        await db.commit()
    return headers, media_id


class _FakeDeterministicEmbedder:
    """Produces a 1024-dim unit vector emphasizing 'hnsw/向量' vs '开场/架构'."""

    async def embed(self, text: str) -> list[float] | None:
        vec = [0.0] * 1024
        low = text.lower()
        vec[0] = 1.0 if ("hnsw" in low or "向量" in low or "余弦" in low) else 0.1
        vec[1] = 1.0 if ("开场" in low or "架构" in low) else 0.1
        return vec


@pytest.mark.asyncio
async def test_auto_mode_routing_and_rate_limit(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, _ = await _register_login_and_upload_long_video(client, "route_user", strong_password)

    r1 = await client.post(
        "/api/analysis/route",
        headers=headers,
        json={"goal": "帮我整理一份学习笔记和 3 道自测题"},
    )
    assert r1.status_code == 200
    assert r1.json()["mode"] == "LEARNING"

    r2 = await client.post(
        "/api/analysis/route",
        headers=headers,
        json={"goal": "帮我审查这个视频有没有夸大或逻辑漏洞"},
    )
    assert r2.status_code == 200
    assert r2.json()["mode"] == "REVIEW"

    # Exhaust default 10/min per-user limit on `route` scope -> 11th returns 429
    for _ in range(8):
        ok = await client.post(
            "/api/analysis/route",
            headers=headers,
            json={"goal": "提取爆点脚本"},
        )
        assert ok.status_code == 200
        assert ok.json()["mode"] == "CREATION"

    limited = await client.post(
        "/api/analysis/route",
        headers=headers,
        json={"goal": "第 11 次请求应被限流"},
    )
    assert limited.status_code == 429
    assert limited.json()["code"] == "USER_RATE_LIMITED"


@pytest.mark.asyncio
async def test_pgvector_hybrid_retrieval_and_evidence_detail(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _register_login_and_upload_long_video(
        client, "rag_user", strong_password
    )

    # 1. Build 5-minute chunks with real pgvector 1024-dim embeddings in PostgreSQL
    async with get_session_factory()() as db:
        retrieval = HybridRetrievalService(db, embedder=_FakeDeterministicEmbedder())
        hits = await retrieval.search_evidence(media_id, "HNSW 向量余弦检索", limit=5)
        assert len(hits) >= 1
        assert hits[0].start_ms == 360_000
        assert hits[0].source == "ASR+OCR"

        chunks = list(
            (await db.scalars(select(VideoChunk).where(VideoChunk.media_id == media_id))).all()
        )
        assert len(chunks) == 2
        assert chunks[0].embedding is not None

    # 2. HTTP evidence search & lazy detail endpoint
    search_resp = await client.get(
        "/api/analysis/evidence/search",
        headers=headers,
        params={"media_id": str(media_id), "query": "HNSW 索引"},
    )
    assert search_resp.status_code == 200
    assert search_resp.json()[0]["start_ms"] == 360_000

    detail_resp = await client.get(
        "/api/analysis/evidence/detail",
        headers=headers,
        params={"media_id": str(media_id), "start_ms": 360_000},
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert "HNSW 索引" in detail["transcript"]
    assert "CREATE INDEX USING hnsw" in detail["ocr_texts"][0]
    assert detail["evidence_frames"] == ["f6.jpg"]


@pytest.mark.asyncio
async def test_two_round_agent_loop_self_heals_on_round_two(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _register_login_and_upload_long_video(
        client, "loop_user", strong_password
    )

    class _SelfHealingLlm:
        def __init__(self) -> None:
            self.exec_calls = 0

        async def route_mode(self, goal: str) -> RouteModeResponse:
            return RouteModeResponse(mode="GENERAL", reason="test")

        async def plan_analysis(
            self, *, goal: str, mode: AnalysisMode, context_text: str
        ) -> tuple[AgentPlan, int]:
            return (
                AgentPlan(tasks=["提炼 HNSW 索引要点", "绑定原始时间戳"], rationale="two-step"),
                50,
            )

        async def generate_analysis(
            self,
            *,
            goal: str,
            mode: AnalysisMode,
            context_text: str,
            plan: AgentPlan | None = None,
            previous_critique: CriticFeedback | None = None,
        ) -> LlmCallResult:
            self.exec_calls += 1
            if self.exec_calls == 1:
                # Round 1 hallucinates a quote -> deterministic verifier forces Round 2!
                return LlmCallResult(
                    payload=AnalysisResultPayload(
                        title="第一轮草稿",
                        conclusions=[
                            ConclusionItem(claim="视频介绍了区块链索引", evidence_indexes=[0])
                        ],
                        evidence=[
                            EvidenceItem(
                                timestamp_ms=365_000,
                                source="ASR",
                                quote="区块链索引",
                            )
                        ],
                    ),
                    model="fake-2round",
                    duration_ms=20,
                    estimated_tokens=150,
                )
            # Round 2 receives critique and produces grounded verbatim quote!
            assert previous_critique is not None
            assert previous_critique.passed is False
            return LlmCallResult(
                payload=AnalysisResultPayload(
                    title="向量检索精修报告",
                    conclusions=[
                        ConclusionItem(
                            claim="HNSW 索引支持近似最近邻余弦检索，大幅提升查询速度",
                            evidence_indexes=[0],
                        )
                    ],
                    evidence=[
                        EvidenceItem(
                            timestamp_ms=365_000,
                            source="ASR",
                            quote="HNSW 索引支持近似最近邻余弦检索，大幅提升百万级向量查询速度",
                        )
                    ],
                ),
                model="fake-2round",
                duration_ms=25,
                estimated_tokens=180,
            )

        async def critique_analysis(
            self,
            *,
            goal: str,
            mode: AnalysisMode,
            context_text: str,
            plan: AgentPlan | None,
            result: AnalysisResultPayload,
        ) -> tuple[CriticFeedback, int]:
            # Even if LLM critic lazily says passed=True, deterministic verifier rejects Round 1!
            return CriticFeedback(passed=True, feedback=""), 30

        async def follow_up_with_tools(
            self,
            *,
            goal: str,
            mode: AnalysisMode,
            report_markdown: str,
            history: Sequence[tuple[str, str]],
            question: str,
            search_fn: SearchEvidenceFn,
        ) -> tuple[str, list[dict[str, Any]]]:
            return "", []

    r = await client.post(
        "/api/analysis/jobs",
        headers=headers,
        json={"media_id": str(media_id), "goal": "总结 HNSW 向量索引", "mode": "GENERAL"},
    )
    assert r.status_code == 202

    llm = _SelfHealingLlm()
    worker = AnalysisWorker(llm_client=llm, embedder=_FakeDeterministicEmbedder())
    assert await worker.run_once() is True
    assert llm.exec_calls == 2

    st = await client.get(
        "/api/analysis/jobs/status",
        headers=headers,
        params={"media_id": str(media_id), "goal": "总结 HNSW 向量索引", "mode": "GENERAL"},
    )
    assert st.status_code == 200
    body = st.json()
    assert body["status"] == "completed"
    assert body["trace_json"]["rounds"] == 2
    trace = body["trace_json"]
    assert trace["elapsed_ms"] >= 0
    assert trace["quality"]["claim_support_rate"] == 1
    assert trace["quality"]["task_completion_rate"] is None
    assert [r["verified"] for r in trace["round_details"]] == [False, True]
    assert trace["round_details"][1]["refreshed"] is True
    assert 360000 in [s["start_ms"] for s in trace["round_details"][1]["segments"]]
    assert trace["round_details"][0]["invalid_citations"] == 1
    assert trace["round_details"][1]["invalid_citations"] == 0
    assert body["plan_json"]["tasks"] == ["提炼 HNSW 索引要点", "绑定原始时间戳"]
    assert "[06:05]" in body["result_json"]["markdown"]

    # Interactive Plan Revision preserves previous_result_json and runs edited plan
    rev = await client.post(
        "/api/analysis/jobs/revise",
        headers=headers,
        json={
            "media_id": str(media_id),
            "goal": "总结 HNSW 向量索引",
            "mode": "GENERAL",
            "tasks": ["重点对比 HNSW 建索引 SQL 语法"],
            "comment": "请补上建索引语句",
        },
    )
    assert rev.status_code == 202
    rev_body = rev.json()
    assert rev_body["job_type"] == "REVISE"
    assert rev_body["plan_json"]["tasks"] == ["重点对比 HNSW 建索引 SQL 语法"]
    assert rev_body["previous_result_json"] is not None


@pytest.mark.asyncio
async def test_follow_up_with_tool_calling_and_feedback(
    strong_password: str,
) -> None:
    class _ToolCallingLlm:
        async def route_mode(self, goal: str) -> RouteModeResponse:
            return RouteModeResponse(mode="GENERAL", reason="test")

        async def plan_analysis(self, **_kw: object) -> tuple[AgentPlan, int]:
            return AgentPlan(tasks=["t"]), 10

        async def generate_analysis(self, **_kw: object) -> LlmCallResult:
            raise NotImplementedError

        async def critique_analysis(self, **_kw: object) -> tuple[CriticFeedback, int]:
            return CriticFeedback(passed=True), 10

        async def follow_up_with_tools(
            self,
            *,
            goal: str,
            mode: AnalysisMode,
            report_markdown: str,
            history: Sequence[tuple[str, str]],
            question: str,
            search_fn: SearchEvidenceFn,
        ) -> tuple[str, list[dict[str, Any]]]:
            hits = await search_fn("HNSW")
            assert len(hits) >= 1
            return (
                f"视频在 [06:00] 讲解了 HNSW 索引（历史轮数={len(history)}）。",
                [{"start_ms": hits[0].start_ms, "source": hits[0].source}],
            )

    from httpx import ASGITransport

    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: _ToolCallingLlm()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        headers, media_id = await _register_login_and_upload_long_video(
            ac, "followup_user", strong_password
        )

        f1 = await ac.post(
            "/api/analysis/follow-up",
            headers=headers,
            json={"media_id": str(media_id), "question": "HNSW 在哪一分钟讲的？"},
        )
        assert f1.status_code == 200
        assert "[06:00]" in f1.json()["answer"]
        assert "历史轮数=0" in f1.json()["answer"]

        f2 = await ac.post(
            "/api/analysis/follow-up",
            headers=headers,
            json={"media_id": str(media_id), "question": "再补充下细节"},
        )
        assert f2.status_code == 200
        assert "历史轮数=1" in f2.json()["answer"]

        hist = await ac.get(
            "/api/analysis/follow-up",
            headers=headers,
            params={"media_id": str(media_id)},
        )
        assert hist.status_code == 200
        assert len(hist.json()) == 2

        fb = await ac.post(
            "/api/analysis/feedback",
            headers=headers,
            json={"media_id": str(media_id), "rating": 1, "comment": "时间戳跳转很准"},
        )
        assert fb.status_code == 201
        assert fb.json()["rating"] == 1

        fb_list = await ac.get(
            "/api/analysis/feedback",
            headers=headers,
            params={"media_id": str(media_id)},
        )
        assert fb_list.status_code == 200
        assert len(fb_list.json()) == 1
