"""Per-media local checkpoints shared by standalone and video-context ASR."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from frameproof_api.config import Settings
from frameproof_api.services.pipeline.asr import AsrClient
from frameproof_api.services.pipeline.ffmpeg import AudioChunk
from frameproof_api.services.storage import LocalStorageBackend, StorageBackend

logger = logging.getLogger(__name__)


def _key(chunk: AudioChunk, settings: Settings) -> str:
    prefix = f"{settings.asr_base_url}\0{settings.asr_model}\0{chunk.start_ms}\0"
    digest = hashlib.sha256(prefix.encode())
    digest.update(chunk.path.read_bytes())
    return digest.hexdigest() + ".txt"


def _read(path: Path, ttl: float) -> str | None:
    try:
        if path.stat().st_mtime > time.time() - ttl:
            return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        pass
    return None


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def transcribe_chunk(
    client: AsrClient,
    chunk: AudioChunk,
    media_id: uuid.UUID,
    storage: StorageBackend,
    settings: Settings,
) -> str:
    if not isinstance(storage, LocalStorageBackend):
        return await client.transcribe(chunk.path)
    key = await asyncio.to_thread(_key, chunk, settings)
    path = storage.resolve_path(f"asr-cache/{media_id}/{key}")
    cached = await asyncio.to_thread(_read, path, settings.asr_cache_ttl_seconds)
    if cached is not None:
        return cached
    text = await client.transcribe(chunk.path)
    try:
        await asyncio.to_thread(_write, path, text)
    except OSError:
        logger.warning("Could not save ASR checkpoint for %s", media_id, exc_info=True)
    return text


async def transcribe_chunks(
    client: AsrClient,
    chunks: Sequence[AudioChunk],
    media_id: uuid.UUID,
    storage: StorageBackend,
    settings: Settings,
) -> list[str]:
    """Bound per-video fanout and preserve positions, including silent chunks."""
    pending = iter(enumerate(chunks))
    results = [""] * len(chunks)
    failures: list[Exception] = []

    async def worker() -> None:
        while not failures:
            entry = next(pending, None)
            if entry is None:
                return
            index, chunk = entry
            try:
                results[index] = await transcribe_chunk(client, chunk, media_id, storage, settings)
            except Exception as exc:
                # Drain in-flight cache writes before the temporary audio directory closes.
                failures.append(exc)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(len(chunks), settings.asr_concurrency)):
            group.create_task(worker())
    if failures:
        raise failures[0]
    return results


def clear_asr_cache(root: Path, *, media_id: uuid.UUID | None = None, ttl: float) -> int:
    base = root / "asr-cache"
    if not base.is_dir() or base.resolve() != base:
        return 0
    cutoff = time.time() - ttl
    removed = 0
    for folder in [base / str(media_id)] if media_id else base.iterdir():
        if not folder.is_dir() or folder.resolve() != folder:
            continue
        if not re.fullmatch(r"[0-9a-f-]{36}", folder.name):
            continue
        try:
            for path in folder.iterdir():
                if not re.fullmatch(r"[a-f0-9]{64}\.(txt|[a-f0-9]{32}\.tmp)", path.name):
                    continue
                if not path.is_symlink() and path.is_file() and path.stat().st_mtime <= cutoff:
                    path.unlink(missing_ok=True)
                    removed += 1
            if not any(folder.iterdir()):
                folder.rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Could not clean ASR cache in %s", folder, exc_info=True)
    return removed
