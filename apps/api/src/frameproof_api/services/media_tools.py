from __future__ import annotations

import asyncio
import hashlib
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.services.events import publish_job_event
from frameproof_api.services.media import MediaService
from frameproof_api.services.pipeline.asr import AsrClient, OpenAICompatibleAsrClient
from frameproof_api.services.pipeline.asr_cache import transcribe_chunk
from frameproof_api.services.pipeline.ffmpeg import split_audio_chunks
from frameproof_api.services.storage import StorageBackend, get_storage

TRANSCRIBE_GOAL = "__FULL_TRANSCRIPT__"


def _transcribe_digest(media_id: uuid.UUID) -> str:
    return hashlib.sha256(f"TRANSCRIBE\x1f{media_id}".encode()).hexdigest()


class MediaToolsService:
    """Standalone full-video ASR transcription jobs and streaming MP3 audio export."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        storage: StorageBackend | None = None,
        asr_client: AsrClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.storage: StorageBackend = storage or get_storage()
        self.asr_client: AsrClient = asr_client or OpenAICompatibleAsrClient(self.settings)

    async def enqueue_transcription(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
    ) -> tuple[AnalysisJob, bool]:
        media = await MediaService(self.db, settings=self.settings).get_owned_media(
            user_id, media_id
        )
        digest = _transcribe_digest(media_id)

        # Return immediately if a completed transcript already exists
        if media.transcript_text:
            existing_job = await self.db.scalar(
                select(AnalysisJob)
                .where(
                    AnalysisJob.media_id == media_id,
                    AnalysisJob.job_type == "TRANSCRIBE",
                    AnalysisJob.status == "completed",
                )
                .order_by(AnalysisJob.created_at.desc())
                .limit(1)
            )
            if existing_job is not None:
                return existing_job, True

        job = AnalysisJob(
            user_id=user_id,
            media_id=media_id,
            job_type="TRANSCRIBE",
            mode="GENERAL",
            goal=TRANSCRIBE_GOAL,
            goal_digest=digest,
            status="queued",
            stage="QUEUED",
            sequence=1,
            max_attempts=3,
        )
        self.db.add(job)
        try:
            await self.db.flush()
            await publish_job_event(self.db, job)
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise AppError(
                409,
                "TRANSCRIBE_ALREADY_ACTIVE",
                "A transcription job for this video is already running.",
            ) from exc
        await self.db.refresh(job)
        return job, False

    async def get_latest_transcription_job(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
    ) -> AnalysisJob:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        job = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type == "TRANSCRIBE",
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )
        if job is None:
            raise AppError(
                404,
                "TRANSCRIBE_NOT_FOUND",
                "No transcription job found for this video.",
            )
        return job

    async def execute_transcription(self, media: MediaFile) -> str:
        """Reuse extracted VideoSegment transcripts if present, otherwise run FFmpeg + ASR."""
        segments = list(
            (
                await self.db.scalars(
                    select(VideoSegment)
                    .where(VideoSegment.media_id == media.id)
                    .order_by(VideoSegment.start_ms.asc())
                )
            ).all()
        )
        seg_lines = [s.transcript.strip() for s in segments if (s.transcript or "").strip()]
        if seg_lines:
            full_text = "\n\n".join(seg_lines)
        else:
            video_path = self.storage.resolve_path(media.storage_key)
            if not video_path.is_file():
                raise FileNotFoundError(f"Video missing on disk: {media.storage_key}")
            with tempfile.TemporaryDirectory(prefix="frameproof-asr-") as tmp_str:
                chunks = await split_audio_chunks(
                    video_path,
                    Path(tmp_str),
                    duration_ms=media.duration_ms,
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                )
                parts: list[str] = []
                for ch in chunks:
                    text = (
                        await transcribe_chunk(
                            self.asr_client, ch, media.id, self.storage, self.settings
                        )
                    ).strip()
                    if text:
                        parts.append(text)
                if not parts:
                    raise RuntimeError("No speech detected in video.")
                full_text = "\n\n".join(parts)

        media.transcript_text = full_text
        await self.db.flush()
        return full_text


async def stream_mp3_audio(
    video_path: Path,
    *,
    ffmpeg_bin: str | None = None,
) -> AsyncIterator[bytes]:
    """Stream on-the-fly FFmpeg MP3 audio directly to the HTTP client without temp files."""
    binary = ffmpeg_bin or get_settings().ffmpeg_bin
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-b:a",
            "128k",
            "-f",
            "mp3",
            "pipe:1",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise AppError(
            503,
            "FFMPEG_MISSING",
            f"FFmpeg binary '{binary}' is not installed on the server.",
        ) from exc

    assert proc.stdout is not None
    try:
        while chunk := await proc.stdout.read(64 * 1024):
            yield chunk
        await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
