from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import socket
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import MediaFile
from frameproof_api.services.events import publish_job_event
from frameproof_api.services.media import sanitize_filename
from frameproof_api.services.pipeline.ffmpeg import probe_duration_ms
from frameproof_api.services.storage import LocalStorageBackend, StorageBackend, get_storage

_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    return False


def validate_public_http_url(raw_url: str, *, resolve_dns: bool = True) -> str:
    """Defense-in-depth SSRF validation enforcing public http/https URLs."""
    url = raw_url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise AppError(400, "INVALID_URL", "Only http:// and https:// URLs are supported.")
    if not parsed.hostname:
        raise AppError(400, "INVALID_URL", "URL is missing a valid hostname.")
    if parsed.username or parsed.password:
        raise AppError(400, "INVALID_URL", "Embedded URL credentials are not allowed.")

    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise AppError(400, "SSRF_BLOCKED", "Private or local network URLs are blocked.")

    # Direct IP literal check
    try:
        if _is_forbidden_ip(host):
            raise AppError(400, "SSRF_BLOCKED", "Private or reserved IP addresses are blocked.")
        return url
    except ValueError:
        pass  # domain name, proceed to DNS resolution

    if not resolve_dns:
        return url

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise AppError(400, "UNRESOLVABLE_HOST", f"Could not resolve host '{host}'.") from exc

    if not infos:
        raise AppError(400, "UNRESOLVABLE_HOST", f"Host '{host}' resolved to no addresses.")

    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        if _is_forbidden_ip(ip_str):
            raise AppError(
                400,
                "SSRF_BLOCKED",
                "URL resolves to a private, loopback, or reserved IP address.",
            )
    return url


def _download_with_ytdlp_sync(url: str, out_dir: Path, max_bytes: int) -> tuple[Path, str]:
    import yt_dlp

    opts = {
        "noplaylist": True,
        "socket_timeout": 30,
        "retries": 5,
        "max_filesize": max_bytes,
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "%(title).120B.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        candidate = Path(filename)
        if not candidate.is_file():
            mp4 = candidate.with_suffix(".mp4")
            if mp4.is_file():
                candidate = mp4
            else:
                files = [p for p in out_dir.iterdir() if p.is_file()]
                if not files:
                    raise RuntimeError("yt-dlp completed without producing a media file.")
                candidate = files[0]
        title = (
            str(info.get("title") or candidate.stem)
            if isinstance(info, dict)
            else candidate.stem
        )
        return candidate, f"WEB_{title}{candidate.suffix or '.mp4'}"


class UrlImportService:
    """Async online video import backed by PostgreSQL job queue + yt-dlp."""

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

    async def enqueue_import(
        self,
        *,
        user_id: uuid.UUID,
        url: str,
        resolve_dns: bool = True,
    ) -> tuple[AnalysisJob, MediaFile]:
        safe_url = validate_public_http_url(url, resolve_dns=resolve_dns)
        parsed = urlparse(safe_url)
        placeholder_name = f"WEB_{(parsed.hostname or 'video')[:60]}.mp4"
        media_id = uuid.uuid4()

        media = MediaFile(
            id=media_id,
            user_id=user_id,
            filename=placeholder_name,
            storage_key=f"videos/{user_id}/{media_id}.mp4",
            size_bytes=0,
            status="UPLOADING",
            source_url=safe_url,
        )
        self.db.add(media)
        await self.db.flush()

        digest = hashlib.sha256(f"URL_IMPORT\x1f{media_id}".encode()).hexdigest()
        job = AnalysisJob(
            user_id=user_id,
            media_id=media.id,
            job_type="URL_IMPORT",
            mode="GENERAL",
            goal=safe_url[:500],
            goal_digest=digest,
            status="queued",
            stage="QUEUED",
            sequence=1,
            max_attempts=2,
        )
        self.db.add(job)
        await self.db.flush()
        await publish_job_event(self.db, job)
        await self.db.commit()
        await self.db.refresh(job)
        await self.db.refresh(media)
        return job, media

    async def execute_import(self, job: AnalysisJob, media: MediaFile) -> MediaFile:
        if not media.source_url:
            raise ValueError("Missing source_url on media record.")
        safe_url = validate_public_http_url(media.source_url)

        if not isinstance(self.storage, LocalStorageBackend):
            raise RuntimeError("URL import requires LocalStorageBackend.")

        with tempfile.TemporaryDirectory(prefix="frameproof-ytdlp-") as tmp_str:
            downloaded_path, raw_name = await asyncio.to_thread(
                _download_with_ytdlp_sync,
                safe_url,
                Path(tmp_str),
                self.settings.max_upload_bytes,
            )
            clean_name, ext = sanitize_filename(raw_name)
            final_key = f"videos/{media.user_id}/{media.id}{ext}"
            final_path = self.storage.resolve_path(final_key)
            final_path.parent.mkdir(parents=True, exist_ok=True)

            data = downloaded_path.read_bytes()
            final_path.write_bytes(data)

            duration_ms = await probe_duration_ms(
                final_path,
                ffprobe_bin=self.settings.ffprobe_bin,
                ignore_missing=True,
            )

            media.filename = clean_name
            media.storage_key = final_key
            media.size_bytes = len(data)
            media.content_hash = hashlib.md5(data).hexdigest()
            media.duration_ms = duration_ms
            media.status = "READY"
            await self.db.flush()
            return media

    async def get_import_job(
        self,
        *,
        user_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> tuple[AnalysisJob, MediaFile | None]:
        job = await self.db.scalar(
            select(AnalysisJob).where(
                AnalysisJob.id == job_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type == "URL_IMPORT",
            )
        )
        if job is None:
            raise AppError(404, "IMPORT_JOB_NOT_FOUND", "URL import job not found.")
        media = await self.db.scalar(select(MediaFile).where(MediaFile.id == job.media_id))
        return job, media
