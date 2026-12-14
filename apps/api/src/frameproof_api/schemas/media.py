from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class MediaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_hash: str | None
    size_bytes: int
    duration_ms: int | None
    status: str
    source_url: str | None
    created_at: datetime


class MediaListResponse(BaseModel):
    items: list[MediaOut]
    next_cursor: uuid.UUID | None


class PlaybackUrlOut(BaseModel):
    url: str
    expires_at: datetime


class VideoSegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    media_id: uuid.UUID
    start_ms: int
    end_ms: int
    transcript: str
    ocr_texts: list[str]
    evidence_frames: list[str]
