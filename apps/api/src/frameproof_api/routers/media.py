from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import aiofiles
from fastapi import APIRouter, Depends, File, Header, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.deps import get_current_user
from frameproof_api.errors import AppError
from frameproof_api.models.auth import User
from frameproof_api.schemas.analysis import AnalysisJobOut
from frameproof_api.schemas.media import (
    InitUploadRequest,
    InitUploadResponse,
    MediaListResponse,
    MediaOut,
    PlaybackUrlOut,
    UploadStatusResponse,
    UrlImportJobOut,
    UrlImportRequest,
    VideoSegmentOut,
)
from frameproof_api.services.auth import AuthService
from frameproof_api.services.events import stream_job_events
from frameproof_api.services.media import (
    MediaService,
    guess_video_mime,
    sign_stream_url,
    verify_stream_signature,
)
from frameproof_api.services.media_tools import MediaToolsService, stream_mp3_audio
from frameproof_api.services.uploads import ChunkUploadService
from frameproof_api.services.url_import import UrlImportService

router = APIRouter(prefix="/api/media", tags=["media"])
_optional_bearer = HTTPBearer(auto_error=False)
_RANGE_CHUNK_SIZE = 256 * 1024  # 256 KiB


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    if not range_header.startswith("bytes="):
        raise AppError(416, "INVALID_RANGE", "Only byte ranges are supported.")
    spec = range_header.removeprefix("bytes=").split(",")[0].strip()
    start_str, sep, end_str = spec.partition("-")
    if not sep:
        raise AppError(416, "INVALID_RANGE", "Malformed Range header.")

    try:
        if start_str == "":
            suffix_len = int(end_str)
            if suffix_len <= 0:
                raise ValueError
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
    except ValueError as exc:
        raise AppError(416, "INVALID_RANGE", "Malformed Range bounds.") from exc

    if start < 0 or start >= file_size or end < start:
        raise AppError(416, "RANGE_NOT_SATISFIABLE", "Requested range not satisfiable.")
    return start, min(end, file_size - 1)


async def _iter_file_range(path: Path, start: int, end: int) -> AsyncIterator[bytes]:
    remaining = end - start + 1
    async with aiofiles.open(path, "rb") as f:
        await f.seek(start)
        while remaining > 0:
            chunk = await f.read(min(_RANGE_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


# ── Direct & Resumable Chunked Upload ─────────────────────────────────────────


@router.post("/upload", response_model=MediaOut, status_code=status.HTTP_201_CREATED)
async def upload_media(
    file: Annotated[UploadFile, File(...)],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MediaOut:
    media = await MediaService(db).upload_direct(user.id, file)
    return MediaOut.model_validate(media)


@router.post(
    "/uploads/init",
    response_model=InitUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def init_chunked_upload(
    payload: InitUploadRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> InitUploadResponse:
    session = await ChunkUploadService(db).init_upload(
        user_id=user.id,
        filename=payload.filename,
        total_chunks=payload.total_chunks,
        size_bytes=payload.size_bytes,
        fingerprint=payload.fingerprint,
    )
    return InitUploadResponse(upload_id=session.id, expires_at=session.expires_at)


@router.get("/uploads/{upload_id}", response_model=UploadStatusResponse)
async def get_upload_status(
    upload_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    fingerprint: Annotated[str | None, Query()] = None,
) -> UploadStatusResponse:
    session = await ChunkUploadService(db).get_status(
        user_id=user.id,
        upload_id=upload_id,
        fingerprint=fingerprint,
    )
    uploaded = sorted(int(k) for k in (session.uploaded_parts or {}))
    return UploadStatusResponse(
        upload_id=session.id,
        total_chunks=session.total_chunks,
        uploaded_chunks=uploaded,
        media_id=session.media_id,
    )


@router.put("/uploads/{upload_id}/chunks/{chunk_index}", status_code=status.HTTP_204_NO_CONTENT)
async def put_upload_chunk(
    upload_id: uuid.UUID,
    chunk_index: int,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    data = await request.body()
    await ChunkUploadService(db).upload_chunk(
        user_id=user.id,
        upload_id=upload_id,
        chunk_index=chunk_index,
        data=data,
    )


@router.post(
    "/uploads/{upload_id}/complete",
    response_model=MediaOut,
    status_code=status.HTTP_201_CREATED,
)
async def complete_chunked_upload(
    upload_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MediaOut:
    media = await ChunkUploadService(db).complete_upload(
        user_id=user.id,
        upload_id=upload_id,
    )
    return MediaOut.model_validate(media)


@router.delete("/uploads/{upload_id}", status_code=status.HTTP_204_NO_CONTENT)
async def abandon_chunked_upload(
    upload_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    await ChunkUploadService(db).abandon_upload(user_id=user.id, upload_id=upload_id)


# ── Async Online URL Import (yt-dlp + SSRF Guard) ────────────────────────────


@router.post("/import-url", response_model=UrlImportJobOut, status_code=status.HTTP_202_ACCEPTED)
async def start_url_import(
    payload: UrlImportRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> UrlImportJobOut:
    job, media = await UrlImportService(db).enqueue_import(user_id=user.id, url=payload.url)
    return UrlImportJobOut(
        job_id=job.id,
        media_id=media.id,
        status=job.status,
        stage=job.stage,
        media=MediaOut.model_validate(media),
        error_message=job.error_message,
    )


@router.get("/import-url/{job_id}", response_model=UrlImportJobOut)
async def get_url_import_status(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> UrlImportJobOut:
    job, media = await UrlImportService(db).get_import_job(user_id=user.id, job_id=job_id)
    return UrlImportJobOut(
        job_id=job.id,
        media_id=job.media_id,
        status=job.status,
        stage=job.stage,
        media=MediaOut.model_validate(media) if media is not None else None,
        error_message=job.error_message,
    )


# ── Library, Playback, Segments & Media Tools ────────────────────────────────


@router.get("", response_model=MediaListResponse)
async def list_media(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    before: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    query: Annotated[str | None, Query(max_length=200)] = None,
) -> MediaListResponse:
    items, next_cursor = await MediaService(db).list_media(
        user.id,
        before=before,
        limit=limit,
        query=query,
    )
    return MediaListResponse(
        items=[MediaOut.model_validate(item) for item in items],
        next_cursor=next_cursor,
    )


@router.get("/{media_id}", response_model=MediaOut)
async def get_media(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MediaOut:
    return MediaOut.model_validate(await MediaService(db).get_owned_media(user.id, media_id))


@router.get("/{media_id}/playback", response_model=PlaybackUrlOut)
async def get_playback_url(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PlaybackUrlOut:
    media = await MediaService(db).get_owned_media(user.id, media_id)
    url, expires_at = sign_stream_url(media.id)
    return PlaybackUrlOut(url=url, expires_at=expires_at)


@router.get("/{media_id}/stream")
async def stream_media(
    media_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    exp: Annotated[int | None, Query()] = None,
    sig: Annotated[str | None, Query()] = None,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_optional_bearer)] = None,
    range_header: Annotated[str | None, Header(alias="Range")] = None,
) -> StreamingResponse:
    service = MediaService(db)

    if exp is not None and sig is not None:
        if not verify_stream_signature(media_id, exp, sig):
            raise AppError(401, "INVALID_SIGNATURE", "Stream URL is invalid or expired.")
        media = await service.get_media_by_id(media_id)
    elif credentials is not None and credentials.credentials:
        _, user = await AuthService(db).authenticate(credentials.credentials)
        media = await service.get_owned_media(user.id, media_id)
    else:
        raise AppError(401, "UNAUTHORIZED", "Missing playback signature or Bearer token.")

    path = service.resolve_local_file(media)
    file_size = path.stat().st_size
    mime = guess_video_mime(media.filename)

    if range_header:
        start, end = _parse_byte_range(range_header, file_size)
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(end - start + 1),
        }
        return StreamingResponse(
            _iter_file_range(path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=mime,
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
    }
    return StreamingResponse(
        _iter_file_range(path, 0, file_size - 1),
        status_code=status.HTTP_200_OK,
        media_type=mime,
        headers=headers,
    )


@router.post("/{media_id}/transcribe", response_model=AnalysisJobOut)
async def enqueue_transcription(
    media_id: uuid.UUID,
    response: Response,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job, from_cache = await MediaToolsService(db).enqueue_transcription(
        user_id=user.id,
        media_id=media_id,
    )
    response.status_code = status.HTTP_200_OK if from_cache else status.HTTP_202_ACCEPTED
    return AnalysisJobOut.model_validate(job)


@router.get("/{media_id}/transcribe/status", response_model=AnalysisJobOut)
async def get_transcription_status(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job = await MediaToolsService(db).get_latest_transcription_job(
        user_id=user.id,
        media_id=media_id,
    )
    return AnalysisJobOut.model_validate(job)


@router.get("/{media_id}/transcribe/events")
async def stream_transcription_events(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> StreamingResponse:
    job = await MediaToolsService(db).get_latest_transcription_job(
        user_id=user.id,
        media_id=media_id,
    )
    return StreamingResponse(
        stream_job_events(job.id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{media_id}/audio")
async def download_audio_mp3(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> StreamingResponse:
    service = MediaService(db)
    media = await service.get_owned_media(user.id, media_id)
    path = service.resolve_local_file(media)
    mp3_name = f"{Path(media.filename).stem}.mp3"
    encoded = quote(mp3_name)
    return StreamingResponse(
        stream_mp3_audio(path),
        media_type="audio/mpeg",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"},
    )


@router.get("/{media_id}/segments", response_model=list[VideoSegmentOut])
async def list_media_segments(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[VideoSegmentOut]:
    segments = await MediaService(db).list_segments(user.id, media_id)
    return [VideoSegmentOut.model_validate(seg) for seg in segments]


@router.delete("/{media_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_media(
    media_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    await MediaService(db).delete_media(user.id, media_id)
