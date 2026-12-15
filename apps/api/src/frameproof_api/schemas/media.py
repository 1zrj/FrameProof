from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class MediaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_hash: str | None
    size_bytes: int
    duration_ms: int | None
    status: str
    source_url: str | None
    transcript_text: str | None = None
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


class InitUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    total_chunks: int = Field(ge=1, le=410)
    size_bytes: int | None = Field(default=None, ge=1, le=2 * 1024 * 1024 * 1024)
    fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")


class InitUploadResponse(BaseModel):
    upload_id: uuid.UUID
    expires_at: datetime


class UploadStatusResponse(BaseModel):
    upload_id: uuid.UUID
    total_chunks: int
    uploaded_chunks: list[int]
    media_id: uuid.UUID | None = None


class UrlImportRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class UrlImportJobOut(BaseModel):
    job_id: uuid.UUID
    media_id: uuid.UUID
    status: str
    stage: str
    media: MediaOut | None = None
    error_message: str | None = None
