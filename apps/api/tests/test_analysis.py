from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from frameproof_api.db import get_session_factory
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import VideoSegment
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
from frameproof_api.services.events import stream_job_events
from frameproof_api.services.jobs import AnalysisWorker, redact_secrets


async def _setup_media_with_segments(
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
        files={"file": ("algo.mp4", b"fake-video-content", "video/mp4")},
    )
    assert up.status_code == 201
    media_id = uuid.UUID(up.json()["id"])

    async with get_session_factory()() as db:
        db.add(
            VideoSegment(
                media_id=media_id,
                start_ms=0,
                end_ms=60_000,
                transcript="今天讲解二叉树前序遍历，顺序是根节点、左子树、右子树。",
                ocr_texts=["前序遍历：Root -> Left -> Right"],
                evidence_frames=[],
            )
        )
        await db.commit()

    return headers, media_id


class _BaseFakeLlm:
    async def route_mode(self, goal: str) -> RouteModeResponse:
        return RouteModeResponse(mode="GENERAL", reason="fake")

    async def plan_analysis(
        self, *, goal: str, mode: AnalysisMode, context_text: str
    ) -> tuple[AgentPlan, int]:
        return AgentPlan(tasks=[f"分析: {goal}"], rationale="test"), 40

    async def critique_analysis(
        self,
        *,
        goal: str,
        mode: AnalysisMode,
        context_text: str,
        plan: AgentPlan | None,
        result: AnalysisResultPayload,
    ) -> tuple[CriticFeedback, int]:
        return CriticFeedback(passed=True, feedback="ok"), 30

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
        return "fake answer", []


class _FakeGroundedLlm(_BaseFakeLlm):
    def __init__(self) -> None:
        self.calls = 0

    async def generate_analysis(
        self,
        *,
        goal: str,
        mode: AnalysisMode,
        context_text: str,
        plan: AgentPlan | None = None,
        previous_critique: CriticFeedback | None = None,
    ) -> LlmCallResult:
        self.calls += 1
        assert "二叉树前序遍历" in context_text
        sections = (
            {
                "outline": ["二叉树遍历定义"],
                "keypoints": ["前序遍历顺序为根左右"],
                "quiz": ["前序遍历第一步访问哪个节点？"],
                "pitfalls": ["不要把前序和中序混淆"],
            }
            if mode == "LEARNING"
            else {}
        )
        return LlmCallResult(
            payload=AnalysisResultPayload(
                title=f"分析报告（{mode}）",
                summary=f"围绕目标「{goal}」总结核心知识点。",
                conclusions=[
                    ConclusionItem(
                        claim="二叉树前序遍历的顺序是根节点、左子树、右子树",
                        evidence_indexes=[0],
                    )
                ],
                evidence=[
                    EvidenceItem(
                        timestamp_ms=15_000,
                        source="ASR",
                        quote="二叉树前序遍历，顺序是根节点、左子树、右子树",
                    )
                ],
                suggestions=["动手实现递归和迭代两种写法"],
                sections=sections,
            ),
            model="fake-deepseek",
            duration_ms=42,
            estimated_tokens=320,
        )


@pytest.mark.asyncio
async def test_enqueue_single_in_flight_worker_execution_and_cache(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _setup_media_with_segments(client, "agent_u1", strong_password)
    req_body = {"media_id": str(media_id), "goal": "整理学习笔记", "mode": "LEARNING"}

    r1 = await client.post("/api/analysis/jobs", headers=headers, json=req_body)
    assert r1.status_code == 202
    job_id = r1.json()["id"]
    assert r1.json()["status"] == "queued"

    dup = await client.post("/api/analysis/jobs", headers=headers, json=req_body)
    assert dup.status_code == 409
    assert dup.json()["code"] == "JOB_ALREADY_ACTIVE"

    llm = _FakeGroundedLlm()
    worker = AnalysisWorker(llm_client=llm)
    assert await worker.run_once() is True
    assert llm.calls == 1

    status_resp = await client.get(
        "/api/analysis/jobs/status",
        headers=headers,
        params={"media_id": str(media_id), "goal": "整理学习笔记", "mode": "LEARNING"},
    )
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["id"] == job_id
    assert body["status"] == "completed"
    assert body["stage"] == "ANALYSIS_COMPLETED"
    assert body["evaluation_json"]["passed"] is True
    assert "[00:15]" in body["result_json"]["markdown"]

    cached = await client.post("/api/analysis/jobs", headers=headers, json=req_body)
    assert cached.status_code == 200
    assert cached.json()["id"] == job_id


@pytest.mark.asyncio
async def test_hallucination_warning_and_checkpoint_resume(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _setup_media_with_segments(client, "agent_u2", strong_password)

    class _HallucinatingLlm(_BaseFakeLlm):
        async def generate_analysis(
            self,
            *,
            goal: str,
            mode: AnalysisMode,
            context_text: str,
            plan: AgentPlan | None = None,
            previous_critique: CriticFeedback | None = None,
        ) -> LlmCallResult:
            return LlmCallResult(
                payload=AnalysisResultPayload(
                    title="幻觉报告",
                    conclusions=[
                        ConclusionItem(claim="视频中推荐了量子数据库", evidence_indexes=[0])
                    ],
                    evidence=[
                        EvidenceItem(timestamp_ms=10_000, source="ASR", quote="量子数据库性能最好")
                    ],
                ),
                model="fake-bad",
                duration_ms=10,
                estimated_tokens=100,
            )

    r = await client.post(
        "/api/analysis/jobs",
        headers=headers,
        json={"media_id": str(media_id), "goal": "总结视频", "mode": "GENERAL"},
    )
    assert r.status_code == 202
    job_id = uuid.UUID(r.json()["id"])

    worker = AnalysisWorker(llm_client=_HallucinatingLlm())
    assert await worker.run_once() is True

    by_id = await client.get(f"/api/analysis/jobs/{job_id}", headers=headers)
    assert by_id.status_code == 200
    assert by_id.json()["status"] == "completed_with_warnings"
    assert "核验提示" in by_id.json()["result_json"]["markdown"]

    # Checkpoint resume: when draft_json exists and max_rounds=1, skips LLM call
    class _MustNotCallLlm(_BaseFakeLlm):
        async def generate_analysis(self, **_kw: object) -> LlmCallResult:
            raise AssertionError("LLM should be skipped when draft_json checkpoint exists")

    from frameproof_api.config import Settings

    resumed_worker = AnalysisWorker(
        llm_client=_MustNotCallLlm(),
        settings=Settings(agent_max_rounds=1),
    )
    resumed_job = await resumed_worker.execute_job(job_id)
    assert resumed_job.status == "completed_with_warnings"


@pytest.mark.asyncio
async def test_transient_error_redacts_secret_and_requeues(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _setup_media_with_segments(client, "agent_u3", strong_password)

    class _FlakyLlm(_BaseFakeLlm):
        async def generate_analysis(self, **_kw: object) -> LlmCallResult:
            raise RuntimeError("Upstream 503 with Bearer my-secret-token and sk-abcdefgh12345")

    r = await client.post(
        "/api/analysis/jobs",
        headers=headers,
        json={"media_id": str(media_id), "goal": "故障重试测试", "mode": "GENERAL"},
    )
    job_id = uuid.UUID(r.json()["id"])

    await AnalysisWorker(llm_client=_FlakyLlm()).run_once()

    async with get_session_factory()() as db:
        job = await db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id))
        assert job is not None
        assert job.status == "queued"
        assert job.stage == "RETRYING"
        assert job.attempts == 1
        assert job.error_message is not None
        assert "my-secret-token" not in job.error_message
        assert "sk-abcdefgh12345" not in job.error_message
        assert "[REDACTED]" in job.error_message

    assert "secret" not in redact_secrets("api_key=super_secret_val")


@pytest.mark.asyncio
async def test_realtime_sse_over_pg_listen_notify(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _setup_media_with_segments(client, "agent_sse", strong_password)
    r = await client.post(
        "/api/analysis/jobs",
        headers=headers,
        json={"media_id": str(media_id), "goal": "SSE 实时推送测试", "mode": "GENERAL"},
    )
    assert r.status_code == 202
    job_id = uuid.UUID(r.json()["id"])

    events: list[dict[str, object]] = []

    async def consume() -> None:
        async for chunk in stream_job_events(job_id):
            if chunk.startswith(":"):
                continue
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line.removeprefix("data: ")))

    consumer_task = asyncio.create_task(consume())
    await asyncio.sleep(0.15)

    worker = AnalysisWorker(llm_client=_FakeGroundedLlm())
    assert await worker.run_once() is True

    await asyncio.wait_for(consumer_task, timeout=5.0)
    assert len(events) >= 2
    seqs = [int(e["sequence"]) for e in events]  # type: ignore[arg-type]
    assert seqs == sorted(seqs)
    assert len(seqs) == len(set(seqs))
    assert events[-1]["status"] == "completed"
    assert events[-1]["stage"] == "ANALYSIS_COMPLETED"
    assert "[00:15]" in str(events[-1]["result_markdown"])


@pytest.mark.asyncio
async def test_worker_recovers_expired_claims_and_fences_old_writes(
    client: AsyncClient,
    strong_password: str,
) -> None:
    from sqlalchemy.orm.exc import StaleDataError

    from frameproof_api.config import Settings

    headers, media_id = await _setup_media_with_segments(client, "resumer", strong_password)
    await client.post(
        "/api/analysis/jobs", headers=headers, json={"media_id": str(media_id), "goal": "recover"}
    )
    worker = AnalysisWorker(settings=Settings(worker_lease_seconds=0.1))
    async with get_session_factory()() as db:
        old = await worker.claim_next_job(db)
        assert old is not None
        old.plan_json = {"tasks": ["resume"]}
        old.max_attempts = 2
        await db.commit()
        assert await worker.reap_stalled_jobs() == 0
        await asyncio.sleep(0.15)
        assert await worker.reap_stalled_jobs() == 1
        async with get_session_factory()() as other:
            retry = await worker.claim_next_job(other)
            assert retry is not None and retry.id == old.id
            assert retry.attempts == 2 and retry.plan_json == {"tasks": ["resume"]}
            assert retry.sequence > old.sequence
            old.status = "completed"
            old.sequence += 1
            with pytest.raises(StaleDataError):
                await db.commit()
            await db.rollback()
            await asyncio.sleep(0.15)
            assert await worker.reap_stalled_jobs() == 1
            await other.refresh(retry)
            assert retry.status == "dead_lettered"


@pytest.mark.asyncio
async def test_slow_analysis_keeps_lease_alive(client: AsyncClient, strong_password: str) -> None:
    from frameproof_api.config import Settings

    headers, media_id = await _setup_media_with_segments(client, "heartbeats", strong_password)
    response = await client.post(
        "/api/analysis/jobs", headers=headers, json={"media_id": str(media_id), "goal": "slow"}
    )
    job_id = response.json()["id"]

    reaped = []

    class SlowLLM(_FakeGroundedLlm):
        async def plan_analysis(self, **kwargs):
            await asyncio.sleep(0.6)
            reaped.append(await worker.reap_stalled_jobs())
            return await super().plan_analysis(**kwargs)

    worker = AnalysisWorker(llm_client=SlowLLM(), settings=Settings(worker_lease_seconds=0.3))
    await worker.run_once()
    assert reaped == [0]
    snapshot = await client.get(f"/api/analysis/jobs/{job_id}", headers=headers)
    assert snapshot.json()["status"].startswith("completed")


@pytest.mark.asyncio
async def test_restore_active_and_recent_reports_are_owner_scoped(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers, media_id = await _setup_media_with_segments(client, "reader", strong_password)
    other, _ = await _setup_media_with_segments(client, "other_reader", strong_password)
    jobs = "/api/analysis/jobs"
    first = await client.post(
        jobs, headers=headers, json={"media_id": str(media_id), "goal": "original"}
    )
    await AnalysisWorker(llm_client=_FakeGroundedLlm()).run_once()
    revision = await client.post(
        f"{jobs}/revise",
        headers=headers,
        json={
            "media_id": str(media_id),
            "goal": "original",
            "mode": "GENERAL",
            "tasks": ["review"],
        },
    )
    await client.post(f"/api/media/{media_id}/transcribe", headers=headers)
    active = await client.get(f"{jobs}/active", headers=headers)
    assert active.status_code == 200
    assert [j["id"] for j in active.json()] == [revision.json()["id"]]
    assert (await client.get(f"{jobs}/active", headers=other)).json() == []
    history = f"{jobs}/history?media_id={media_id}"
    assert (await client.get(history, headers=other)).status_code == 404
    assert (await client.get(f"/api/media/{media_id}", headers=other)).status_code == 404
    reopened = await client.get(f"/api/media/{media_id}", headers=headers)
    assert reopened.json()["id"] == str(media_id)
    await AnalysisWorker(llm_client=_FakeGroundedLlm()).run_once()
    reports = (await client.get(history, headers=headers)).json()
    assert [j["id"] for j in reports] == [revision.json()["id"], first.json()["id"]]
    assert "result_json" not in reports[0]
    detail = await client.get(f"{jobs}/{reports[1]['id']}", headers=headers)
    assert detail.json()["result_json"]["markdown"]


@pytest.mark.asyncio
async def test_worker_restart_resumes_interrupted_analysis(
    client: AsyncClient,
    strong_password: str,
) -> None:
    from frameproof_api.config import Settings

    headers, media_id = await _setup_media_with_segments(client, "restart", strong_password)
    created = await client.post(
        "/api/analysis/jobs", headers=headers, json={"media_id": str(media_id), "goal": "restart"}
    )
    entered = asyncio.Event()

    class Interrupted(_FakeGroundedLlm):
        async def generate_analysis(self, **kwargs):
            entered.set()
            await asyncio.Event().wait()

    settings = Settings(
        worker_lease_seconds=0.45,
        worker_reaper_interval_seconds=0.05,
        worker_poll_interval_seconds=0.05,
    )
    worker = AnalysisWorker(llm_client=Interrupted(), settings=settings)
    worker.start()
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        await worker.stop()

    replacement = AnalysisWorker(llm_client=_FakeGroundedLlm(), settings=settings)
    replacement.start()
    try:
        async with asyncio.timeout(5):
            while True:
                response = await client.get(
                    f"/api/analysis/jobs/{created.json()['id']}", headers=headers
                )
                if response.json()["status"].startswith("completed"):
                    break
                await asyncio.sleep(0.05)
        assert response.json()["attempts"] == 2
        assert response.json()["result_json"]["markdown"]
    finally:
        await replacement.stop()
