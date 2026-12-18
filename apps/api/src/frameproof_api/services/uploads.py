from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiofiles
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.media import MediaFile
from frameproof_api.models.upload import UploadSession
from frameproof_api.services.media import sanitize_filename
from frameproof_api.services.pipeline.ffmpeg import probe_duration_ms
from frameproof_api.services.storage import LocalStorageBackend, StorageBackend, get_storage

MAX_CHUNK_BYTES = 5 * 1024 * 1024  # 5 MiB
UPLOAD_TTL_HOURS = 24
logger = logging.getLogger(__name__)


def _sweep_temporary_files(root: Path, active: set[str], cutoff: float) -> int:
    """Remove only old application-owned temporary files. Never follow directory links."""
    removed = 0
    for category in ("chunk-uploads", "videos"):
        base = root / category
        if not base.is_dir() or base.resolve() != base:
            continue
        for folder in base.iterdir():
            try:
                if str(uuid.UUID(folder.name)) != folder.name:
                    continue
            except ValueError:
                continue
            if not folder.is_dir() or folder.resolve() != folder:
                continue
            if category == "chunk-uploads" and folder.name in active:
                continue
            try:
                for path in folder.iterdir():
                    if category == "chunk-uploads":
                        if not re.fullmatch(r"part-\d{5,}", path.name):
                            continue
                    elif not re.fullmatch(r"[a-f0-9-]{36}\.\w+\.(part|merge)", path.name):
                        continue
                    if path.is_symlink() or not path.is_file() or path.stat().st_mtime >= cutoff:
                        continue
                    path.unlink(missing_ok=True)
                    removed += 1
                if category == "chunk-uploads" and not any(folder.iterdir()):
                    folder.rmdir()
            except FileNotFoundError:
                continue  # Concurrent sweep or upload completion.
            except OSError:
                logger.warning("Unable to clean temporary files in %s", folder, exc_info=True)
    return removed


def compute_manifest_fingerprint(part_sha256_hexes: list[str]) -> str:
    """Compute SHA-256 over the concatenated raw 32-byte SHA-256 digests of every chunk."""
    raw_concat = b"".join(bytes.fromhex(h) for h in part_sha256_hexes)
    return hashlib.sha256(raw_concat).hexdigest()


def _chunk_key(upload_id: uuid.UUID, index: int) -> str:
    return f"chunk-uploads/{upload_id}/part-{index:05d}"


class ChunkUploadService:
    """Durable 5 MiB resumable chunked upload service backed by PostgreSQL + StorageBackend."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        storage: StorageBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.storage: StorageBackend = storage or get_storage()
        self.settings = settings or get_settings()

    async def init_upload(
        self,
        *,
        user_id: uuid.UUID,
        filename: str,
        total_chunks: int,
        size_bytes: int | None = None,
        fingerprint: str | None = None,
    ) -> UploadSession:
        clean_name, _ = sanitize_filename(filename)
        if size_bytes is not None and size_bytes > self.settings.max_upload_bytes:
            raise AppError(413, "FILE_TOO_LARGE", "File exceeds maximum upload size.")

        session = UploadSession(
            user_id=user_id,
            filename=clean_name,
            total_chunks=total_chunks,
            size_bytes=size_bytes,
            fingerprint=fingerprint.lower() if fingerprint else None,
            uploaded_parts={},
            expires_at=datetime.now(UTC) + timedelta(hours=UPLOAD_TTL_HOURS),
        )
        self.db.add(session)
        await self.db.commit()
        await self.db.refresh(session)
        return session

    async def get_status(
        self,
        *,
        user_id: uuid.UUID,
        upload_id: uuid.UUID,
        fingerprint: str | None = None,
    ) -> UploadSession:
        session = await self.db.scalar(
            select(UploadSession).where(
                UploadSession.id == upload_id,
                UploadSession.user_id == user_id,
            )
        )
        if session is None:
            raise AppError(410, "UPLOAD_EXPIRED", "Upload session no longer exists.")

        if session.media_id is None and session.expires_at <= datetime.now(UTC):
            raise AppError(410, "UPLOAD_EXPIRED", "Upload session has expired.")

        if (
            fingerprint
            and session.fingerprint
            and fingerprint.lower() != session.fingerprint.lower()
        ):
            raise AppError(
                410,
                "FINGERPRINT_MISMATCH",
                "Local file fingerprint does not match this upload session.",
            )
        return session

    async def upload_chunk(
        self,
        *,
        user_id: uuid.UUID,
        upload_id: uuid.UUID,
        chunk_index: int,
        data: bytes,
    ) -> None:
        if not data:
            raise AppError(400, "EMPTY_CHUNK", "Chunk payload is empty.")
        if len(data) > MAX_CHUNK_BYTES:
            raise AppError(413, "CHUNK_TOO_LARGE", "Chunk exceeds 5 MiB limit.")

        session = await self.db.scalar(
            select(UploadSession)
            .where(UploadSession.id == upload_id, UploadSession.user_id == user_id)
            .with_for_update()
        )
        if session is None or (
            session.media_id is None and session.expires_at <= datetime.now(UTC)
        ):
            raise AppError(410, "UPLOAD_EXPIRED", "Upload session expired or not found.")
        if session.media_id is not None:
            return  # already completed idempotently
        if chunk_index < 0 or chunk_index >= session.total_chunks:
            raise AppError(400, "INVALID_CHUNK_INDEX", "Chunk index out of bounds.")

        chunk_sha = hashlib.sha256(data).hexdigest()
        parts = dict(session.uploaded_parts or {})
        existing_sha = parts.get(str(chunk_index))
        if existing_sha is not None:
            if existing_sha != chunk_sha:
                raise AppError(
                    409,
                    "CHUNK_MISMATCH",
                    f"Chunk {chunk_index} was previously uploaded with different content.",
                )
            return

        await self.storage.save_bytes(_chunk_key(upload_id, chunk_index), data)
        parts[str(chunk_index)] = chunk_sha
        session.uploaded_parts = parts
        await self.db.commit()

    async def complete_upload(
        self,
        *,
        user_id: uuid.UUID,
        upload_id: uuid.UUID,
    ) -> MediaFile:
        session = await self.db.scalar(
            select(UploadSession)
            .where(UploadSession.id == upload_id, UploadSession.user_id == user_id)
            .with_for_update()
        )
        if session is None:
            raise AppError(410, "UPLOAD_EXPIRED", "Upload session not found.")

        # Idempotent replay if already committed
        if session.media_id is not None:
            existing = await self.db.scalar(
                select(MediaFile).where(MediaFile.id == session.media_id)
            )
            if existing is not None:
                return existing

        if session.expires_at <= datetime.now(UTC):
            raise AppError(410, "UPLOAD_EXPIRED", "Upload session has expired.")

        parts = dict(session.uploaded_parts or {})
        missing = [i for i in range(session.total_chunks) if str(i) not in parts]
        if missing:
            raise AppError(
                400,
                "INCOMPLETE_UPLOAD",
                f"Missing {len(missing)} chunk(s), starting at index {missing[0]}.",
            )

        ordered_hashes = [parts[str(i)] for i in range(session.total_chunks)]
        if session.fingerprint:
            actual_fp = compute_manifest_fingerprint(ordered_hashes)
            if actual_fp.lower() != session.fingerprint.lower():
                raise AppError(
                    400,
                    "FINGERPRINT_MISMATCH",
                    "Merged chunk fingerprint does not match declared file fingerprint.",
                )

        if not isinstance(self.storage, LocalStorageBackend):
            raise AppError(501, "STORAGE_UNSUPPORTED", "Chunk merge requires local storage.")

        _, ext = sanitize_filename(session.filename)
        media_id = uuid.uuid4()
        final_key = f"videos/{user_id}/{media_id}{ext}"
        final_path = self.storage.resolve_path(final_key)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = final_path.with_suffix(final_path.suffix + ".merge")

        md5 = hashlib.md5()
        total_size = 0
        try:
            async with aiofiles.open(tmp_path, "wb") as out:
                for idx in range(session.total_chunks):
                    part_path = self.storage.resolve_path(_chunk_key(upload_id, idx))
                    if not part_path.is_file():
                        raise AppError(
                            410,
                            "CHUNK_MISSING_ON_DISK",
                            f"Chunk {idx} is missing on storage; please re-upload.",
                        )
                    async with aiofiles.open(part_path, "rb") as src:
                        while buf := await src.read(1024 * 1024):
                            total_size += len(buf)
                            if total_size > self.settings.max_upload_bytes:
                                raise AppError(413, "FILE_TOO_LARGE", "Merged file exceeds 2 GiB.")
                            md5.update(buf)
                            await out.write(buf)
            tmp_path.replace(final_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        duration_ms = await probe_duration_ms(
            final_path,
            ffprobe_bin=self.settings.ffprobe_bin,
            ignore_missing=True,
        )

        media = MediaFile(
            id=media_id,
            user_id=user_id,
            filename=session.filename,
            storage_key=final_key,
            content_hash=md5.hexdigest(),
            size_bytes=total_size,
            duration_ms=duration_ms,
            status="READY",
        )
        self.db.add(media)
        await self.db.flush()
        session.media_id = media.id
        await self.db.commit()
        await self.db.refresh(media)

        # Clean up temporary chunk parts after commit
        await self._delete_chunk_files(upload_id, session.total_chunks)
        return media

    async def abandon_upload(self, *, user_id: uuid.UUID, upload_id: uuid.UUID) -> None:
        session = await self.db.scalar(
            select(UploadSession).where(
                UploadSession.id == upload_id,
                UploadSession.user_id == user_id,
            )
        )
        if session is None:
            return
        total = session.total_chunks
        await self.db.execute(delete(UploadSession).where(UploadSession.id == upload_id))
        await self.db.commit()
        await self._delete_chunk_files(upload_id, total)

    async def cleanup_expired(self) -> int:
        now = datetime.now(UTC)
        expired = list(
            (
                await self.db.scalars(
                    select(UploadSession)
                    .where(
                        UploadSession.media_id.is_(None),
                        UploadSession.expires_at <= now,
                    )
                    .with_for_update(skip_locked=True)
                )
            ).all()
        )
        cleaned = 0
        for sess in expired:
            try:
                await self._delete_chunk_files(sess.id, sess.total_chunks)
            except OSError:
                logger.warning("Will retry cleanup of upload %s", sess.id, exc_info=True)
                continue
            await self.db.delete(sess)
            cleaned += 1
        if expired:
            await self.db.commit()
        return cleaned

    async def cleanup_orphans(self) -> int:
        if not isinstance(self.storage, LocalStorageBackend):
            return 0
        cutoff = datetime.now(UTC) - timedelta(hours=UPLOAD_TTL_HOURS)
        ids = await self.db.scalars(
            select(UploadSession.id).where(UploadSession.media_id.is_(None))
        )
        return await asyncio.to_thread(
            _sweep_temporary_files, self.storage.root, {str(uid) for uid in ids}, cutoff.timestamp()
        )

    async def _delete_chunk_files(self, upload_id: uuid.UUID, total_chunks: int) -> None:
        for idx in range(total_chunks):
            await self.storage.delete(_chunk_key(upload_id, idx))
        if isinstance(self.storage, LocalStorageBackend):
            folder = self.storage.resolve_path(f"chunk-uploads/{upload_id}")
            if folder.is_dir():
                try:
                    folder.rmdir()
                except OSError:
                    pass
