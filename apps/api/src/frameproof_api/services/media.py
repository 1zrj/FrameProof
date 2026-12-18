from __future__ import annotations

import asyncio
import hashlib
import hmac
import mimetypes
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.services.pipeline.asr_cache import clear_asr_cache
from frameproof_api.services.pipeline.ffmpeg import probe_duration_ms
from frameproof_api.services.storage import LocalStorageBackend, StorageBackend, get_storage

ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
_SAFE_FILENAME_RE = re.compile(r"[^\w.\-\u4e00-\u9fff ]+")


def sanitize_filename(raw_name: str | None) -> tuple[str, str]:
    base = Path(raw_name or "video.mp4").name.strip()
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise AppError(
            400,
            "UNSUPPORTED_MEDIA_TYPE",
            f"Unsupported video extension '{ext or '(none)'}'. Allowed: {allowed}.",
        )
    cleaned = _SAFE_FILENAME_RE.sub("_", base)[:200].strip(" ._")
    if not cleaned or not cleaned.lower().endswith(ext):
        cleaned = f"video{ext}"
    return cleaned, ext


def guess_video_mime(filename: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or "video/mp4"


def sign_stream_url(
    media_id: uuid.UUID,
    *,
    settings: Settings | None = None,
) -> tuple[str, datetime]:
    cfg = settings or get_settings()
    expires_at = datetime.now(UTC) + timedelta(seconds=cfg.stream_url_ttl_seconds)
    exp_ts = int(expires_at.timestamp())
    sig = _compute_stream_sig(media_id, exp_ts, cfg.stream_sign_secret)
    return f"/api/media/{media_id}/stream?exp={exp_ts}&sig={sig}", expires_at


def verify_stream_signature(
    media_id: uuid.UUID,
    exp_ts: int,
    sig: str,
    *,
    settings: Settings | None = None,
) -> bool:
    cfg = settings or get_settings()
    if exp_ts < int(datetime.now(UTC).timestamp()):
        return False
    expected = _compute_stream_sig(media_id, exp_ts, cfg.stream_sign_secret)
    return hmac.compare_digest(expected, sig)


def _compute_stream_sig(media_id: uuid.UUID, exp_ts: int, secret: str) -> str:
    payload = f"{media_id}:{exp_ts}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


class MediaService:
    def __init__(
        self,
        db: AsyncSession,
        storage: StorageBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.storage: StorageBackend = storage or get_storage()
        self.settings = settings or get_settings()

    async def upload_direct(
        self,
        user_id: uuid.UUID,
        upload: UploadFile,
        *,
        probe: bool = True,
    ) -> MediaFile:
        filename, ext = sanitize_filename(upload.filename)
        file_uuid = uuid.uuid4()
        storage_key = f"videos/{user_id}/{file_uuid}{ext}"

        stored = await self.storage.save_upload(
            storage_key,
            upload,
            max_bytes=self.settings.max_upload_bytes,
        )

        duration_ms: int | None = None
        if probe:
            duration_ms = await probe_duration_ms(
                self.storage.resolve_path(storage_key),
                ffprobe_bin=self.settings.ffprobe_bin,
                ignore_missing=True,
            )

        media = MediaFile(
            id=file_uuid,
            user_id=user_id,
            filename=filename,
            storage_key=stored.storage_key,
            content_hash=stored.md5_hex,
            size_bytes=stored.size_bytes,
            duration_ms=duration_ms,
            status="READY",
        )
        self.db.add(media)
        try:
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            await self.storage.delete(stored.storage_key)
            raise
        await self.db.refresh(media)
        return media

    async def list_media(
        self,
        user_id: uuid.UUID,
        *,
        before: uuid.UUID | None = None,
        limit: int = 24,
        query: str | None = None,
    ) -> tuple[list[MediaFile], uuid.UUID | None]:
        clamped_limit = max(1, min(limit, 100))
        conditions = [MediaFile.user_id == user_id]

        if query and query.strip():
            escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append(MediaFile.filename.ilike(f"%{escaped}%", escape="\\"))

        if before is not None:
            cursor_row = await self.db.scalar(
                select(MediaFile).where(
                    MediaFile.id == before,
                    MediaFile.user_id == user_id,
                )
            )
            if cursor_row is not None:
                conditions.append(
                    or_(
                        MediaFile.created_at < cursor_row.created_at,
                        and_(
                            MediaFile.created_at == cursor_row.created_at,
                            MediaFile.id < cursor_row.id,
                        ),
                    )
                )

        stmt = (
            select(MediaFile)
            .where(*conditions)
            .order_by(MediaFile.created_at.desc(), MediaFile.id.desc())
            .limit(clamped_limit + 1)
        )
        rows = list((await self.db.scalars(stmt)).all())
        has_more = len(rows) > clamped_limit
        items = rows[:clamped_limit]
        next_cursor = items[-1].id if has_more and items else None
        return items, next_cursor

    async def get_owned_media(self, user_id: uuid.UUID, media_id: uuid.UUID) -> MediaFile:
        media = await self.db.scalar(
            select(MediaFile).where(MediaFile.id == media_id, MediaFile.user_id == user_id)
        )
        if media is None:
            raise AppError(404, "MEDIA_NOT_FOUND", "Media file not found.")
        return media

    async def get_media_by_id(self, media_id: uuid.UUID) -> MediaFile:
        media = await self.db.scalar(select(MediaFile).where(MediaFile.id == media_id))
        if media is None:
            raise AppError(404, "MEDIA_NOT_FOUND", "Media file not found.")
        return media

    async def list_segments(
        self,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
    ) -> list[VideoSegment]:
        await self.get_owned_media(user_id, media_id)
        stmt = (
            select(VideoSegment)
            .where(VideoSegment.media_id == media_id)
            .order_by(VideoSegment.start_ms.asc())
        )
        return list((await self.db.scalars(stmt)).all())

    async def delete_media(self, user_id: uuid.UUID, media_id: uuid.UUID) -> None:
        media = await self.get_owned_media(user_id, media_id)
        segments = list(
            (
                await self.db.scalars(
                    select(VideoSegment).where(VideoSegment.media_id == media.id)
                )
            ).all()
        )
        keys_to_delete = [media.storage_key]
        if media.cover_key:
            keys_to_delete.append(media.cover_key)
        for seg in segments:
            keys_to_delete.extend(seg.evidence_frames or [])

        await self.db.delete(media)
        await self.db.commit()

        if isinstance(self.storage, LocalStorageBackend):
            await asyncio.to_thread(clear_asr_cache, self.storage.root, media_id=media_id, ttl=0)
        for key in keys_to_delete:
            if not key.startswith("#"):
                await self.storage.delete(key)

    def resolve_local_file(self, media: MediaFile) -> Path:
        if not isinstance(self.storage, LocalStorageBackend):
            raise AppError(501, "STREAM_NOT_SUPPORTED", "Direct streaming requires local storage.")
        path = self.storage.resolve_path(media.storage_key)
        if not path.is_file():
            raise AppError(404, "MEDIA_BLOB_MISSING", "Media file is missing from storage.")
        return path
