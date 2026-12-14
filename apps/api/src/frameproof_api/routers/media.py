from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated

import aiofiles
from fastapi import APIRouter, Depends, File, Header, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.deps import get_current_user
from frameproof_api.errors import AppError
from frameproof_api.models.auth import User
from frameproof_api.schemas.media import (
    MediaListResponse,
    MediaOut,
    PlaybackUrlOut,
    VideoSegmentOut,
)
from frameproof_api.services.auth import AuthService
from frameproof_api.services.media import (
    MediaService,
    guess_video_mime,
    sign_stream_url,
    verify_stream_signature,
)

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


@router.post("/upload", response_model=MediaOut, status_code=status.HTTP_201_CREATED)
async def upload_media(
    file: Annotated[UploadFile, File(...)],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MediaOut:
    media = await MediaService(db).upload_direct(user.id, file)
    return MediaOut.model_validate(media)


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
