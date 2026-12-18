from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update

from frameproof_api.db import get_session_factory
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.auth import User
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.upload import UploadSession
from frameproof_api.services.jobs import AnalysisWorker
from frameproof_api.services.uploads import ChunkUploadService, compute_manifest_fingerprint
from frameproof_api.services.url_import import validate_public_http_url


async def _register_and_login(
    client: AsyncClient,
    username: str,
    password: str,
) -> dict[str, str]:
    reg = await client.post(
        "/api/auth/register",
        json={"username": username, "password": password},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['token']}"}


@pytest.mark.asyncio
async def test_chunked_resumable_upload_fingerprint_410_and_gc(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers = await _register_and_login(client, "chunk_user", strong_password)
    part0 = b"AAAA" * 1024
    part1 = b"BBBB" * 1024
    full = part0 + part1
    fp = compute_manifest_fingerprint(
        [hashlib.sha256(part0).hexdigest(), hashlib.sha256(part1).hexdigest()]
    )

    init = await client.post(
        "/api/media/uploads/init",
        headers=headers,
        json={
            "filename": "big_lecture.mp4",
            "total_chunks": 2,
            "size_bytes": len(full),
            "fingerprint": fp,
        },
    )
    assert init.status_code == 201
    upload_id = init.json()["upload_id"]

    # Upload chunk 0, verify status shows [0]
    p0 = await client.put(
        f"/api/media/uploads/{upload_id}/chunks/0",
        headers=headers,
        content=part0,
    )
    assert p0.status_code == 204

    st = await client.get(
        f"/api/media/uploads/{upload_id}",
        headers=headers,
        params={"fingerprint": fp},
    )
    assert st.status_code == 200
    assert st.json()["uploaded_chunks"] == [0]

    # Fingerprint mismatch returns 410 Gone
    bad_fp = await client.get(
        f"/api/media/uploads/{upload_id}",
        headers=headers,
        params={"fingerprint": "0" * 64},
    )
    assert bad_fp.status_code == 410

    # Tampered re-upload of chunk 0 returns 409
    tampered = await client.put(
        f"/api/media/uploads/{upload_id}/chunks/0",
        headers=headers,
        content=b"XXXX",
    )
    assert tampered.status_code == 409

    # Upload chunk 1 and complete
    p1 = await client.put(
        f"/api/media/uploads/{upload_id}/chunks/1",
        headers=headers,
        content=part1,
    )
    assert p1.status_code == 204

    done = await client.post(f"/api/media/uploads/{upload_id}/complete", headers=headers)
    assert done.status_code == 201
    media = done.json()
    assert media["size_bytes"] == len(full)
    assert media["content_hash"] == hashlib.md5(full).hexdigest()

    # Completing again is idempotent and returns same media ID
    replay = await client.post(f"/api/media/uploads/{upload_id}/complete", headers=headers)
    assert replay.status_code == 201
    assert replay.json()["id"] == media["id"]

    # Expired session GC test
    init2 = await client.post(
        "/api/media/uploads/init",
        headers=headers,
        json={"filename": "orphan.mp4", "total_chunks": 1, "size_bytes": 10},
    )
    orphan_id = uuid.UUID(init2.json()["upload_id"])
    async with get_session_factory()() as db:
        await db.execute(
            update(UploadSession)
            .where(UploadSession.id == orphan_id)
            .values(expires_at=datetime.now(UTC) - timedelta(hours=1))
        )
        await db.commit()
        cleaned = await ChunkUploadService(db).cleanup_expired()
        assert cleaned == 1

    gone = await client.get(f"/api/media/uploads/{orphan_id}", headers=headers)
    assert gone.status_code == 410


def test_ssrf_url_validator_blocks_private_and_loopback() -> None:
    blocked_urls = [
        "file:///etc/passwd",
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.10/router",
        "http://100.64.0.5/cgnat",
        "http://user:pass@example.com/video.mp4",
    ]
    for bad in blocked_urls:
        with pytest.raises(AppError) as exc_info:
            validate_public_http_url(bad, resolve_dns=False)
        assert exc_info.value.status_code == 400

    assert (
        validate_public_http_url("https://93.184.216.34/video.mp4", resolve_dns=False)
        == "https://93.184.216.34/video.mp4"
    )


@pytest.mark.asyncio
async def test_async_url_import_job_lifecycle(
    client: AsyncClient,
    strong_password: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = await _register_and_login(client, "url_user", strong_password)

    # SSRF rejected immediately at API boundary
    ssrf = await client.post(
        "/api/media/import-url",
        headers=headers,
        json={"url": "http://127.0.0.1:9000/internal.mp4"},
    )
    assert ssrf.status_code == 400
    assert ssrf.json()["code"] == "SSRF_BLOCKED"

    # Mock yt-dlp download for a public IP URL
    def fake_download(_url: str, out_dir: Path, _max_bytes: int) -> tuple[Path, str]:
        p = out_dir / "sample.mp4"
        p.write_bytes(b"downloaded-mp4-bytes")
        return p, "WEB_demo_talk.mp4"

    monkeypatch.setattr(
        "frameproof_api.services.url_import._download_with_ytdlp_sync",
        fake_download,
    )

    enqueued = await client.post(
        "/api/media/import-url",
        headers=headers,
        json={"url": "https://93.184.216.34/watch?v=123"},
    )
    assert enqueued.status_code == 202
    job_id = enqueued.json()["job_id"]

    assert await AnalysisWorker().run_once() is True

    polled = await client.get(f"/api/media/import-url/{job_id}", headers=headers)
    assert polled.status_code == 200
    body = polled.json()
    assert body["status"] == "completed"
    assert body["media"]["filename"] == "WEB_demo_talk.mp4"
    assert body["media"]["status"] == "READY"
    assert body["media"]["size_bytes"] == len(b"downloaded-mp4-bytes")


@pytest.mark.asyncio
async def test_standalone_transcription_and_admin_replay(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers = await _register_and_login(client, "tools_user", strong_password)
    up = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("talk.mp4", b"video-bytes", "video/mp4")},
    )
    media_id = uuid.UUID(up.json()["id"])

    # Seed segments so standalone transcription reuses them cleanly
    async with get_session_factory()() as db:
        db.add(
            VideoSegment(
                media_id=media_id,
                start_ms=0,
                end_ms=60_000,
                transcript="第一段语音转写内容。",
                ocr_texts=[],
                evidence_frames=[],
            )
        )
        await db.commit()

    tr = await client.post(f"/api/media/{media_id}/transcribe", headers=headers)
    assert tr.status_code == 202
    assert await AnalysisWorker().run_once() is True

    st = await client.get(f"/api/media/{media_id}/transcribe/status", headers=headers)
    assert st.status_code == 200
    assert st.json()["status"] == "completed"
    assert "第一段语音转写内容" in st.json()["result_json"]["transcript"]

    # Non-admin denied on /api/admin/failed-jobs
    denied = await client.get("/api/admin/failed-jobs", headers=headers)
    assert denied.status_code == 403

    # Promote user to ADMIN and mark a job dead_lettered, then replay
    async with get_session_factory()() as db:
        await db.execute(update(User).where(User.username == "tools_user").values(role="ADMIN"))
        job = await db.scalar(select(AnalysisJob).where(AnalysisJob.media_id == media_id).limit(1))
        assert job is not None
        job.status = "dead_lettered"
        job.stage = "DEAD_LETTERED"
        job.error_message = "simulated failure"
        await db.commit()
        dead_id = job.id

    failed_list = await client.get("/api/admin/failed-jobs", headers=headers)
    assert failed_list.status_code == 200
    assert any(j["id"] == str(dead_id) for j in failed_list.json())

    replayed = await client.post(f"/api/admin/failed-jobs/{dead_id}/replay", headers=headers)
    assert replayed.status_code == 202
    assert replayed.json()["status"] == "queued"
    assert replayed.json()["stage"] == "MANUAL_REPLAY"


@pytest.mark.asyncio
async def test_scheduled_gc_removes_only_stale_uploads(
    client: AsyncClient,
    strong_password: str,
) -> None:
    import asyncio
    import os

    from frameproof_api.config import Settings

    headers = await _register_and_login(client, "gc_user", strong_password)
    settings = Settings(upload_gc_interval_seconds=0.05)
    root = settings.resolved_storage_dir

    async def upload_part() -> Path:
        init = await client.post(
            "/api/media/uploads/init",
            headers=headers,
            json={"filename": "test.mp4", "total_chunks": 1, "size_bytes": 5},
        )
        uid = init.json()["upload_id"]
        part = await client.put(
            f"/api/media/uploads/{uid}/chunks/0", headers=headers, content=b"hello"
        )
        assert part.status_code == 204
        return root / "chunk-uploads" / uid / "part-00000"

    active = await upload_part()
    expired = await upload_part()
    orphan = root / "chunk-uploads" / str(uuid.uuid4()) / "part-00001"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"old")
    fresh = orphan.with_name("part-00002")
    fresh.write_bytes(b"new")
    merge = root / "videos" / str(uuid.uuid4()) / f"{uuid.uuid4()}.mp4.merge"
    merge.parent.mkdir(parents=True)
    merge.write_bytes(b"merge")
    for path in (orphan, active, merge):
        os.utime(path, (100, 100))
    worker = AnalysisWorker(settings=settings)
    worker.start()
    try:
        async with asyncio.timeout(3):
            while orphan.exists() or merge.exists():
                await asyncio.sleep(0.02)
            async with get_session_factory()() as db:
                await db.execute(
                    update(UploadSession)
                    .where(UploadSession.id == uuid.UUID(expired.parent.name))
                    .values(expires_at=datetime.now(UTC) - timedelta(hours=1))
                )
                await db.commit()
            while expired.exists():
                await asyncio.sleep(0.02)
    finally:
        await worker.stop()
    assert active.read_bytes() == b"hello"
    assert fresh.read_bytes() == b"new"


@pytest.mark.asyncio
async def test_gc_retries_only_blocked_session(
    client: AsyncClient,
    strong_password: str,
) -> None:
    from frameproof_api.services.storage import LocalStorageBackend

    headers = await _register_and_login(client, "gc_blocked", strong_password)
    ids = []
    for _ in range(2):
        init = await client.post(
            "/api/media/uploads/init",
            headers=headers,
            json={
                "filename": "file.mp4",
                "total_chunks": 1,
                "size_bytes": 1,
            },
        )
        ids.append(uuid.UUID(init.json()["upload_id"]))

    class BlockedFilesystem(LocalStorageBackend):
        async def delete(self, key: str) -> None:
            if str(ids[0]) in key:
                raise PermissionError("file in use")
            await super().delete(key)

    async with get_session_factory()() as db:
        await db.execute(
            update(UploadSession).values(expires_at=datetime.now(UTC) - timedelta(hours=1))
        )
        await db.commit()
        assert await ChunkUploadService(db, storage=BlockedFilesystem()).cleanup_expired() == 1
        assert await db.get(UploadSession, ids[1]) is None
        assert await ChunkUploadService(db).cleanup_expired() == 1
