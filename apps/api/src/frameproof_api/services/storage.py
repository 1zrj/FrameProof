from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import aiofiles
from fastapi import UploadFile

from frameproof_api.config import get_settings
from frameproof_api.errors import AppError

_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass(frozen=True, slots=True)
class StoredFile:
    storage_key: str
    size_bytes: int
    md5_hex: str


class StorageBackend(Protocol):
    async def save_upload(
        self,
        key: str,
        upload: UploadFile,
        *,
        max_bytes: int,
    ) -> StoredFile: ...

    async def save_bytes(self, key: str, data: bytes) -> StoredFile: ...

    def resolve_path(self, key: str) -> Path: ...

    async def delete(self, key: str) -> None: ...


class LocalStorageBackend:
    """Local filesystem storage behind a clean interface (swappable for S3/R2 later)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().resolved_storage_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, key: str) -> Path:
        clean_key = key.lstrip("/").replace("\\", "/")
        candidate = (self.root / clean_key).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise AppError(400, "INVALID_STORAGE_KEY", "Invalid storage path.") from exc
        return candidate

    async def save_upload(
        self,
        key: str,
        upload: UploadFile,
        *,
        max_bytes: int,
    ) -> StoredFile:
        dest = self.resolve_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + ".part")

        hasher = hashlib.md5()
        total_bytes = 0
        try:
            async with aiofiles.open(tmp_dest, "wb") as out:
                while chunk := await upload.read(_STREAM_CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise AppError(
                            413,
                            "FILE_TOO_LARGE",
                            f"File exceeds maximum size of {max_bytes} bytes.",
                        )
                    hasher.update(chunk)
                    await out.write(chunk)

            if total_bytes == 0:
                raise AppError(400, "EMPTY_FILE", "Uploaded file is empty.")

            tmp_dest.replace(dest)
            return StoredFile(
                storage_key=key,
                size_bytes=total_bytes,
                md5_hex=hasher.hexdigest(),
            )
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

    async def save_bytes(self, key: str, data: bytes) -> StoredFile:
        dest = self.resolve_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(dest, "wb") as out:
            await out.write(data)
        return StoredFile(
            storage_key=key,
            size_bytes=len(data),
            md5_hex=hashlib.md5(data).hexdigest(),
        )

    async def delete(self, key: str) -> None:
        path = self.resolve_path(key)
        path.unlink(missing_ok=True)


def get_storage() -> LocalStorageBackend:
    return LocalStorageBackend()
