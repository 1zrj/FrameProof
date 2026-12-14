from __future__ import annotations

import hashlib

import pytest
from httpx import AsyncClient

from frameproof_api.config import get_settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.media import VideoSegment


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
async def test_upload_validation_and_md5(client: AsyncClient, strong_password: str) -> None:
    headers = await _register_and_login(client, "uploader", strong_password)

    bad_ext = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["code"] == "UNSUPPORTED_MEDIA_TYPE"

    empty = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert empty.status_code == 400
    assert empty.json()["code"] == "EMPTY_FILE"

    payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
    ok = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("lecture_01.mp4", payload, "video/mp4")},
    )
    assert ok.status_code == 201
    body = ok.json()
    assert body["filename"] == "lecture_01.mp4"
    assert body["size_bytes"] == len(payload)
    assert body["content_hash"] == hashlib.md5(payload).hexdigest()
    assert body["status"] == "READY"


@pytest.mark.asyncio
async def test_list_cursor_pagination_search_and_isolation(
    client: AsyncClient,
    strong_password: str,
) -> None:
    alice = await _register_and_login(client, "alice_media", strong_password)
    bob = await _register_and_login(client, "bob_media", strong_password)

    for name in ["alpha_lecture.mp4", "beta_demo.mp4", "gamma_lecture.mp4"]:
        res = await client.post(
            "/api/media/upload",
            headers=alice,
            files={"file": (name, name.encode(), "video/mp4")},
        )
        assert res.status_code == 201

    page1 = await client.get("/api/media?limit=2", headers=alice)
    assert page1.status_code == 200
    p1 = page1.json()
    assert len(p1["items"]) == 2
    assert p1["next_cursor"] is not None

    page2 = await client.get(f"/api/media?limit=2&before={p1['next_cursor']}", headers=alice)
    assert page2.status_code == 200
    p2 = page2.json()
    assert len(p2["items"]) == 1
    assert p2["next_cursor"] is None

    search = await client.get("/api/media?query=LECTURE", headers=alice)
    assert search.status_code == 200
    names = {item["filename"] for item in search.json()["items"]}
    assert names == {"alpha_lecture.mp4", "gamma_lecture.mp4"}

    # Bob cannot see or delete Alice's videos
    bob_list = await client.get("/api/media", headers=bob)
    assert bob_list.status_code == 200
    assert bob_list.json()["items"] == []

    alice_id = p1["items"][0]["id"]
    bob_del = await client.delete(f"/api/media/{alice_id}", headers=bob)
    assert bob_del.status_code == 404


@pytest.mark.asyncio
async def test_signed_playback_range_streaming_and_cascade_delete(
    client: AsyncClient,
    strong_password: str,
) -> None:
    headers = await _register_and_login(client, "streamer", strong_password)
    payload = bytes(range(100))

    up = await client.post(
        "/api/media/upload",
        headers=headers,
        files={"file": ("clip.mp4", payload, "video/mp4")},
    )
    assert up.status_code == 201
    media_id = up.json()["id"]

    pb = await client.get(f"/api/media/{media_id}/playback", headers=headers)
    assert pb.status_code == 200
    stream_url = pb.json()["url"]

    # Stream partial range WITHOUT Authorization header (using signed URL like <video>)
    partial = await client.get(stream_url, headers={"Range": "bytes=10-19"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == "bytes 10-19/100"
    assert partial.content == payload[10:20]

    # Tampered signature is rejected
    tampered = await client.get(stream_url[:-4] + "0000")
    assert tampered.status_code == 401

    # Invalid range returns 416
    bad_range = await client.get(stream_url, headers={"Range": "bytes=500-600"})
    assert bad_range.status_code == 416

    # Insert a segment + evidence file, then delete media and confirm cleanup
    evidence_rel = f"evidence-frames/{media_id}/f0.jpg"
    evidence_path = get_settings().resolved_storage_dir / evidence_rel
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_bytes(b"fake-jpg")

    async with get_session_factory()() as db:
        db.add(
            VideoSegment(
                media_id=media_id,
                start_ms=0,
                end_ms=60_000,
                transcript="hello world",
                ocr_texts=["Slide 1"],
                evidence_frames=[evidence_rel],
            )
        )
        await db.commit()

    segs = await client.get(f"/api/media/{media_id}/segments", headers=headers)
    assert segs.status_code == 200
    assert len(segs.json()) == 1

    deleted = await client.delete(f"/api/media/{media_id}", headers=headers)
    assert deleted.status_code == 204
    assert not evidence_path.exists()
