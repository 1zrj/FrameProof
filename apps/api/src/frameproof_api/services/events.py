from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.schemas.analysis import TERMINAL_JOB_STATUSES, TaskEventPayload

NOTIFY_CHANNEL = "frameproof_task_events"

_STAGE_MESSAGES: dict[str, str] = {
    "QUEUED": "任务已入队，等待执行…",
    "MANUAL_REPLAY": "管理员已触发手动重放，排队执行中…",
    "REVISION_PENDING": "已收到修订计划，排队重跑中…",
    "CONSUMING": "Worker 已领取任务，准备开始…",
    "URL_DOWNLOADING": "正在通过 yt-dlp 下载在线视频…",
    "TRANSCRIBING": "正在执行全视频语音转文字（ASR）…",
    "VIDEO_CONTEXT": "正在解析视频音轨与关键帧画面…",
    "CONTEXT_COMPLETED": "多模态视频上下文已就绪",
    "VIDEO_INDEX": "正在准备章节索引与分层摘要…",
    "RETRIEVAL": "正在执行 5 分钟分块与 pgvector 混合证据检索…",
    "PLAN_COMPLETED": "Planner 执行计划已生成",
    "EXECUTOR_STARTED": "Executor 正在生成结构化分析结论…",
    "EXECUTOR_COMPLETED": "分析草稿已生成，进入核验阶段…",
    "CRITIC_STARTED": "Critic 与确定性核验器正在审计时间戳与引文…",
    "CRITIC_PASSED": "Critic 审核通过！",
    "CRITIC_RETRY_REQUIRED": "Critic 发现缺口或未核验引文，正在定向补充证据重试…",
    "EVIDENCE_REFRESHED": "已补充定向证据，开始第 2 轮精修…",
    "ANALYSIS_COMPLETED": "分析完成，全部引文已通过核验",
    "ANALYSIS_COMPLETED_WITH_WARNINGS": "分析完成（部分引文需人工核对）",
    "RETRYING": "遇到临时异常，准备重试…",
    "FAILED": "分析失败",
    "DEAD_LETTERED": "重试次数耗尽，任务已进入失败队列",
}


def build_task_event(job: AnalysisJob) -> TaskEventPayload:
    result_md: str | None = None
    if isinstance(job.result_json, dict):
        raw_md = job.result_json.get("markdown")
        if isinstance(raw_md, str):
            result_md = raw_md
    return TaskEventPayload(
        job_id=job.id,
        media_id=job.media_id,
        status=job.status,
        stage=job.stage,
        sequence=job.sequence,
        message=_STAGE_MESSAGES.get(job.stage, job.stage),
        plan=job.plan_json,
        result_markdown=result_md,
        evaluation=job.evaluation_json,
        trace=job.trace_json,
        error_message=job.error_message,
    )


def format_sse_frame(event_name: str, data: dict[str, Any] | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"


async def publish_job_event(db: AsyncSession, job: AnalysisJob) -> None:
    """Emit a lightweight PG NOTIFY signal (keeps payload well below PG's 8KB NOTIFY limit)."""
    signal = json.dumps(
        {
            "job_id": str(job.id),
            "media_id": str(job.media_id),
            "status": job.status,
            "stage": job.stage,
            "sequence": job.sequence,
        }
    )
    await db.execute(
        text("SELECT pg_notify(:channel, :payload)"),
        {"channel": NOTIFY_CHANNEL, "payload": signal},
    )


def _raw_asyncpg_dsn(database_url: str) -> str:
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


async def stream_job_events(
    job_id: uuid.UUID,
    *,
    settings: Settings | None = None,
) -> AsyncIterator[str]:
    """Stream SSE events for a job using subscribe-before-snapshot over PG LISTEN/NOTIFY."""
    cfg = settings or get_settings()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def _on_notify(_conn: Any, _pid: int, _channel: str, payload: str) -> None:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return
        if parsed.get("job_id") == str(job_id):
            queue.put_nowait(parsed)

    conn = await asyncpg.connect(_raw_asyncpg_dsn(cfg.database_url))
    try:
        # 1. Subscribe BEFORE reading snapshot so no transition can be missed
        await conn.add_listener(NOTIFY_CHANNEL, _on_notify)

        last_seq = 0
        initial = await _load_job_snapshot(job_id)
        if initial is None:
            yield format_sse_frame(
                "task-status",
                {
                    "job_id": str(job_id),
                    "status": "failed",
                    "stage": "FAILED",
                    "sequence": 1,
                    "message": "任务不存在",
                },
            )
            return

        event = build_task_event(initial)
        last_seq = event.sequence
        yield format_sse_frame("task-status", event.model_dump(mode="json"))
        if event.status in TERMINAL_JOB_STATUSES:
            return

        # 2. Stream subsequent transitions with periodic keep-alive heartbeats
        while True:
            try:
                signal = await asyncio.wait_for(
                    queue.get(),
                    timeout=cfg.sse_heartbeat_seconds,
                )
            except TimeoutError:
                yield ": keep-alive\n\n"
                refreshed = await _load_job_snapshot(job_id)
                if refreshed is not None and refreshed.sequence > last_seq:
                    ev = build_task_event(refreshed)
                    last_seq = ev.sequence
                    yield format_sse_frame("task-status", ev.model_dump(mode="json"))
                    if ev.status in TERMINAL_JOB_STATUSES:
                        return
                continue

            sig_seq = int(signal.get("sequence", 0))
            if sig_seq <= last_seq:
                continue

            refreshed = await _load_job_snapshot(job_id)
            if refreshed is None:
                return
            if refreshed.sequence <= last_seq:
                continue
            ev = build_task_event(refreshed)
            last_seq = ev.sequence
            yield format_sse_frame("task-status", ev.model_dump(mode="json"))
            if ev.status in TERMINAL_JOB_STATUSES:
                return
    finally:
        try:
            await conn.remove_listener(NOTIFY_CHANNEL, _on_notify)
        finally:
            await conn.close()


async def _load_job_snapshot(job_id: uuid.UUID) -> AnalysisJob | None:
    async with get_session_factory()() as db:
        return await db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id))
