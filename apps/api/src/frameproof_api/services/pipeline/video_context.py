from __future__ import annotations

import asyncio
import logging
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.services.pipeline.asr import AsrClient, OpenAICompatibleAsrClient
from frameproof_api.services.pipeline.asr_cache import transcribe_chunk
from frameproof_api.services.pipeline.dhash import compute_dhash, is_near_duplicate
from frameproof_api.services.pipeline.ffmpeg import (
    extract_keyframes,
    probe_duration_ms,
    split_audio_chunks,
)
from frameproof_api.services.pipeline.ocr import OcrEngine, RapidOcrEngine
from frameproof_api.services.storage import StorageBackend, get_storage

logger = logging.getLogger(__name__)
WINDOW_MS = 60_000


@dataclass(frozen=True, slots=True)
class TranscriptPart:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True, slots=True)
class FramePart:
    timestamp_ms: int
    ocr_text: str
    evidence_frame: str


@dataclass(slots=True)
class SegmentDraft:
    start_ms: int
    end_ms: int
    transcript: str = ""
    ocr_texts: list[str] = field(default_factory=list)
    evidence_frames: list[str] = field(default_factory=list)


def merge_to_segments(
    transcripts: list[TranscriptPart],
    frames: list[FramePart],
    *,
    duration_ms: int | None = None,
    window_ms: int = WINDOW_MS,
) -> list[SegmentDraft]:
    """Align ASR transcripts and OCR keyframes into 60-second VideoSegment buckets."""
    buckets: dict[int, SegmentDraft] = {}

    def _bucket(ts_ms: int, hint_end_ms: int | None = None) -> SegmentDraft:
        win_start = (max(0, ts_ms) // window_ms) * window_ms
        win_end = win_start + window_ms
        if duration_ms and duration_ms > win_start:
            win_end = min(win_end, duration_ms)
        if hint_end_ms and hint_end_ms > win_start:
            win_end = max(win_end, min(hint_end_ms, win_start + window_ms))
        if win_end <= win_start:
            win_end = win_start + 1000

        draft = buckets.get(win_start)
        if draft is None:
            draft = SegmentDraft(start_ms=win_start, end_ms=win_end)
            buckets[win_start] = draft
        elif win_end > draft.end_ms:
            draft.end_ms = win_end
        return draft

    for part in transcripts:
        cleaned = part.text.strip()
        if not cleaned:
            continue
        draft = _bucket(part.start_ms, part.end_ms)
        draft.transcript = f"{draft.transcript}\n{cleaned}".strip() if draft.transcript else cleaned

    for frame in frames:
        cleaned = frame.ocr_text.strip()
        if not cleaned:
            continue
        draft = _bucket(frame.timestamp_ms)
        if cleaned not in draft.ocr_texts:
            draft.ocr_texts.append(cleaned)
        if frame.evidence_frame and frame.evidence_frame not in draft.evidence_frames:
            draft.evidence_frames.append(frame.evidence_frame)

    return [buckets[key] for key in sorted(buckets)]


class VideoContextBuilder:
    """Dual-branch (ASR + Keyframe/dHash/OCR) multimodal context extractor."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        storage: StorageBackend | None = None,
        asr_client: AsrClient | None = None,
        ocr_engine: OcrEngine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.storage: StorageBackend = storage or get_storage()
        self.settings = settings or get_settings()
        self.asr_client: AsrClient = asr_client or OpenAICompatibleAsrClient(self.settings)
        self.ocr_engine: OcrEngine = ocr_engine or RapidOcrEngine()

    async def build(self, media: MediaFile, *, force: bool = False) -> list[VideoSegment]:
        if not force:
            existing = await self._load_segments(media.id)
            if existing:
                return existing

            reused = await self._try_reuse_by_content_hash(media)
            if reused is not None:
                return reused

        video_path = self.storage.resolve_path(media.storage_key)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file missing on disk: {media.storage_key}")

        duration_ms = media.duration_ms
        if duration_ms is None:
            duration_ms = await probe_duration_ms(
                video_path,
                ffprobe_bin=self.settings.ffprobe_bin,
                ignore_missing=True,
            )
            if duration_ms is not None:
                media.duration_ms = duration_ms

        with tempfile.TemporaryDirectory(prefix="frameproof-ctx-") as tmp_str:
            work_dir = Path(tmp_str)
            asr_task = self._run_asr_branch(media.id, video_path, work_dir / "audio", duration_ms)
            ocr_task = self._run_visual_branch(
                media.id, video_path, work_dir / "frames", duration_ms
            )

            asr_res, ocr_res = await asyncio.gather(asr_task, ocr_task, return_exceptions=True)

            transcripts: list[TranscriptPart] = []
            frames: list[FramePart] = []
            errors: list[str] = []

            if isinstance(asr_res, BaseException):
                logger.warning("ASR branch failed for media %s: %s", media.id, asr_res)
                errors.append(f"ASR: {asr_res}")
            else:
                transcripts = asr_res

            if isinstance(ocr_res, BaseException):
                logger.warning("Visual OCR branch failed for media %s: %s", media.id, ocr_res)
                errors.append(f"OCR: {ocr_res}")
            else:
                frames = ocr_res

            drafts = merge_to_segments(transcripts, frames, duration_ms=duration_ms)
            if not drafts:
                detail = "; ".join(errors) if errors else "No speech or on-screen text detected."
                raise RuntimeError(f"Failed to extract any multimodal context: {detail}")

            return await self._persist_segments(media, drafts)

    async def _run_asr_branch(
        self,
        media_id: uuid.UUID,
        video_path: Path,
        audio_dir: Path,
        duration_ms: int | None,
    ) -> list[TranscriptPart]:
        chunks = await split_audio_chunks(
            video_path,
            audio_dir,
            duration_ms=duration_ms,
            ffmpeg_bin=self.settings.ffmpeg_bin,
        )
        parts: list[TranscriptPart] = []
        for chunk in chunks:
            text = await transcribe_chunk(
                self.asr_client, chunk, media_id, self.storage, self.settings
            )
            if text.strip():
                parts.append(
                    TranscriptPart(start_ms=chunk.start_ms, end_ms=chunk.end_ms, text=text)
                )
        return parts

    async def _run_visual_branch(
        self,
        media_id: uuid.UUID,
        video_path: Path,
        frame_dir: Path,
        duration_ms: int | None,
    ) -> list[FramePart]:
        if not self.settings.ocr_enabled:
            return []

        extracted = await extract_keyframes(
            video_path,
            frame_dir,
            duration_ms=duration_ms,
            max_frames=self.settings.media_max_frames,
            ffmpeg_bin=self.settings.ffmpeg_bin,
        )
        results: list[FramePart] = []
        prev_hash: int | None = None

        for frame in extracted:
            cur_hash = await asyncio.to_thread(compute_dhash, frame.path)
            if prev_hash is not None and is_near_duplicate(prev_hash, cur_hash):
                continue

            ocr_text = (await self.ocr_engine.extract_text(frame.path)).strip()
            if not ocr_text:
                continue

            prev_hash = cur_hash
            frame_key = (
                f"evidence-frames/{media_id}/"
                f"frame_{frame.timestamp_ms:09d}_{frame.index:05d}.jpg"
            )
            await self.storage.save_bytes(frame_key, frame.path.read_bytes())
            results.append(
                FramePart(
                    timestamp_ms=frame.timestamp_ms,
                    ocr_text=ocr_text,
                    evidence_frame=frame_key,
                )
            )
        return results

    async def _load_segments(self, media_id: uuid.UUID) -> list[VideoSegment]:
        stmt = (
            select(VideoSegment)
            .where(VideoSegment.media_id == media_id)
            .order_by(VideoSegment.start_ms.asc())
        )
        return list((await self.db.scalars(stmt)).all())

    async def _try_reuse_by_content_hash(self, media: MediaFile) -> list[VideoSegment] | None:
        if not media.content_hash:
            return None
        donor_id = await self.db.scalar(
            select(MediaFile.id)
            .join(VideoSegment, VideoSegment.media_id == MediaFile.id)
            .where(
                MediaFile.user_id == media.user_id,
                MediaFile.content_hash == media.content_hash,
                MediaFile.id != media.id,
            )
            .limit(1)
        )
        if donor_id is None:
            return None

        donor_segments = await self._load_segments(donor_id)
        if not donor_segments:
            return None

        drafts = [
            SegmentDraft(
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                transcript=seg.transcript,
                ocr_texts=list(seg.ocr_texts or []),
                evidence_frames=list(seg.evidence_frames or []),
            )
            for seg in donor_segments
        ]
        return await self._persist_segments(media, drafts)

    async def _persist_segments(
        self,
        media: MediaFile,
        drafts: list[SegmentDraft],
    ) -> list[VideoSegment]:
        await self.db.execute(delete(VideoSegment).where(VideoSegment.media_id == media.id))
        rows = [
            VideoSegment(
                media_id=media.id,
                start_ms=d.start_ms,
                end_ms=d.end_ms,
                transcript=d.transcript,
                ocr_texts=d.ocr_texts,
                evidence_frames=d.evidence_frames,
            )
            for d in drafts
        ]
        self.db.add_all(rows)
        await self.db.commit()
        return await self._load_segments(media.id)
