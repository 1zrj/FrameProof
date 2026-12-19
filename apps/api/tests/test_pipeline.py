from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw
from sqlalchemy import select

from frameproof_api.config import Settings, get_settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.auth import User
from frameproof_api.models.media import MediaFile
from frameproof_api.services.auth import hash_password
from frameproof_api.services.pipeline import (
    AudioChunk,
    ExtractedFrame,
    FramePart,
    OpenAICompatibleAsrClient,
    TranscriptPart,
    VideoContextBuilder,
    build_keyframe_filter,
    compute_dhash,
    hamming_distance,
    is_near_duplicate,
    merge_to_segments,
    parse_showinfo_timestamps,
)
from frameproof_api.services.pipeline.asr import AsrPermanentError
from frameproof_api.services.storage import LocalStorageBackend


def _make_slide_image(path: Path, *, mode: str) -> Path:
    img = Image.new("RGB", (320, 180), color=(20, 20, 20))
    draw = ImageDraw.Draw(img)
    if mode == "left_bar":
        draw.rectangle([10, 10, 140, 170], fill=(240, 240, 240))
    elif mode == "left_bar_dim":
        draw.rectangle([10, 10, 140, 170], fill=(225, 225, 225))
    elif mode == "right_bar":
        draw.rectangle([180, 10, 310, 170], fill=(240, 240, 240))
    img.save(path, format="JPEG")
    return path


def test_dhash_deduplication(tmp_path: Path) -> None:
    a = _make_slide_image(tmp_path / "a.jpg", mode="left_bar")
    a_dim = _make_slide_image(tmp_path / "a_dim.jpg", mode="left_bar_dim")
    b = _make_slide_image(tmp_path / "b.jpg", mode="right_bar")

    ha = compute_dhash(a)
    ha_dim = compute_dhash(a_dim)
    hb = compute_dhash(b)

    assert is_near_duplicate(ha, ha_dim, threshold=5)
    assert hamming_distance(ha, hb) > 5
    assert not is_near_duplicate(ha, hb, threshold=5)


def test_ffmpeg_filter_and_showinfo_parser() -> None:
    vf = build_keyframe_filter(duration_ms=3_600_000, max_frames=600)
    assert "gt(scene\\,0.35)" in vf
    assert "gte(t-prev_selected_t\\,6)" in vf
    assert "gte(t-prev_selected_t\\,30)" in vf

    sample_stderr = "\n".join(
        [
            "[Parsed_showinfo_2 @ 0x1] n:   0 pts:      0 pts_time:0       pos:48 fmt:yuv420p",
            "[Parsed_showinfo_2 @ 0x1] n:   1 pts:  12345 pts_time:31.250  pos:99 fmt:yuv420p",
            "[Parsed_showinfo_2 @ 0x1] n:   2 pts:  99999 pts_time:125.4   pos:12 fmt:yuv420p",
        ]
    )
    parsed = parse_showinfo_timestamps(sample_stderr)
    assert parsed == {0: 0, 1: 31250, 2: 125400}


def test_merge_to_segments_aligns_60s_windows() -> None:
    transcripts = [
        TranscriptPart(start_ms=0, end_ms=60_000, text="Intro to binary trees"),
        TranscriptPart(start_ms=60_000, end_ms=115_000, text="Preorder traversal root left right"),
    ]
    frames = [
        FramePart(timestamp_ms=15_000, ocr_text="Binary Tree", evidence_frame="f1.jpg"),
        FramePart(timestamp_ms=45_000, ocr_text="Binary Tree", evidence_frame="f2.jpg"),
        FramePart(
            timestamp_ms=72_000,
            ocr_text="Preorder: Root -> L -> R",
            evidence_frame="f3.jpg",
        ),
    ]
    segments = merge_to_segments(transcripts, frames, duration_ms=115_000)
    assert len(segments) == 2

    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 60_000
    assert segments[0].transcript == "Intro to binary trees"
    assert segments[0].ocr_texts == ["Binary Tree"]  # deduplicated
    assert segments[0].evidence_frames == ["f1.jpg", "f2.jpg"]

    assert segments[1].start_ms == 60_000
    assert segments[1].end_ms == 115_000
    assert segments[1].ocr_texts == ["Preorder: Root -> L -> R"]


@pytest.mark.asyncio
async def test_asr_client_retries_transient_and_fails_fast_on_401(tmp_path: Path) -> None:
    audio = tmp_path / "chunk_00000.mp3"
    audio.write_bytes(b"fake-mp3")

    calls = 0

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="upstream busy")
        return httpx.Response(200, json={"text": "hello from asr"})

    settings = Settings(asr_api_key="test-key", asr_base_url="https://asr.test/v1/transcriptions")
    client = OpenAICompatibleAsrClient(
        settings,
        transport=httpx.MockTransport(flaky_handler),
        max_attempts=3,
        base_backoff_seconds=0.01,
    )
    text = await client.transcribe(audio)
    assert text == "hello from asr"
    assert calls == 2

    auth_calls = 0

    def unauth_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, text="bad key")

    client_401 = OpenAICompatibleAsrClient(
        settings,
        transport=httpx.MockTransport(unauth_handler),
        max_attempts=3,
        base_backoff_seconds=0.01,
    )
    with pytest.raises(AsrPermanentError):
        await client_401.transcribe(audio)
    assert auth_calls == 1


@pytest.mark.asyncio
async def test_video_context_builder_dedup_degradation_and_md5_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = LocalStorageBackend(get_settings().resolved_storage_dir)

    async with get_session_factory()() as db:
        user = User(username="pipe_user", password_hash=hash_password("FrameProof!2026"))
        db.add(user)
        await db.commit()
        await db.refresh(user)

        stored1 = await storage.save_bytes("videos/v1.mp4", b"identical-video-bytes")
        media1 = MediaFile(
            user_id=user.id,
            filename="v1.mp4",
            storage_key=stored1.storage_key,
            content_hash=stored1.md5_hex,
            size_bytes=stored1.size_bytes,
            duration_ms=90_000,
        )
        db.add(media1)
        await db.commit()
        await db.refresh(media1)

        async def fake_split_audio(_v: Path, out_dir: Path, **_kw: object) -> list[AudioChunk]:
            out_dir.mkdir(parents=True, exist_ok=True)
            c0 = out_dir / "chunk_00000.mp3"
            c1 = out_dir / "chunk_00001.mp3"
            c0.write_bytes(b"a0")
            c1.write_bytes(b"a1")
            return [
                AudioChunk(index=0, start_ms=0, end_ms=60_000, path=c0),
                AudioChunk(index=1, start_ms=60_000, end_ms=90_000, path=c1),
            ]

        async def fake_extract_frames(
            _v: Path,
            out_dir: Path,
            **_kw: object,
        ) -> list[ExtractedFrame]:
            out_dir.mkdir(parents=True, exist_ok=True)
            f0 = _make_slide_image(out_dir / "frame_000001.jpg", mode="left_bar")
            f1 = _make_slide_image(out_dir / "frame_000002.jpg", mode="left_bar_dim")  # dup!
            f2 = _make_slide_image(out_dir / "frame_000003.jpg", mode="right_bar")
            return [
                ExtractedFrame(index=0, timestamp_ms=5_000, path=f0),
                ExtractedFrame(index=1, timestamp_ms=25_000, path=f1),
                ExtractedFrame(index=2, timestamp_ms=70_000, path=f2),
            ]

        monkeypatch.setattr(
            "frameproof_api.services.pipeline.video_context.split_audio_chunks",
            fake_split_audio,
        )
        monkeypatch.setattr(
            "frameproof_api.services.pipeline.video_context.extract_keyframes",
            fake_extract_frames,
        )

        ocr_calls = 0

        class FakeAsr:
            async def transcribe(self, audio_path: Path) -> str:
                return f"speech:{audio_path.stem}"

        class FakeOcr:
            async def extract_text(self, image_path: Path) -> str:
                nonlocal ocr_calls
                ocr_calls += 1
                return f"slide:{image_path.stem}"

        builder = VideoContextBuilder(
            db,
            storage=storage,
            asr_client=FakeAsr(),
            ocr_engine=FakeOcr(),
        )
        segs = await builder.build(media1)
        assert len(segs) == 2
        assert ocr_calls == 2  # frame 2 was skipped by dHash!
        assert segs[0].transcript == "speech:chunk_00000"
        assert segs[0].ocr_texts == ["slide:frame_000001"]
        assert segs[1].ocr_texts == ["slide:frame_000003"]

        # Content-hash MD5 reuse on a second media with identical bytes
        stored2 = await storage.save_bytes("videos/v2.mp4", b"identical-video-bytes")
        media2 = MediaFile(
            user_id=user.id,
            filename="v2_copy.mp4",
            storage_key=stored2.storage_key,
            content_hash=stored2.md5_hex,
            size_bytes=stored2.size_bytes,
            duration_ms=90_000,
        )
        db.add(media2)
        await db.commit()
        await db.refresh(media2)

        class FailingAsr:
            async def transcribe(self, _audio_path: Path) -> str:
                raise AssertionError("Should have reused segments by content_hash")

        reused = await VideoContextBuilder(
            db,
            storage=storage,
            asr_client=FailingAsr(),
            ocr_engine=FakeOcr(),
        ).build(media2)
        assert len(reused) == 2
        assert reused[0].transcript == "speech:chunk_00000"

        # Graceful single-branch degradation: ASR fails, OCR survives
        stored3 = await storage.save_bytes("videos/v3.mp4", b"unique-silent-video")
        media3 = MediaFile(
            user_id=user.id,
            filename="silent.mp4",
            storage_key=stored3.storage_key,
            content_hash=stored3.md5_hex,
            size_bytes=stored3.size_bytes,
            duration_ms=90_000,
        )
        db.add(media3)
        await db.commit()
        await db.refresh(media3)

        class BrokenAsr:
            async def transcribe(self, _audio_path: Path) -> str:
                raise RuntimeError("ASR unavailable")

        degraded = await VideoContextBuilder(
            db,
            storage=storage,
            asr_client=BrokenAsr(),
            ocr_engine=FakeOcr(),
        ).build(media3)
        assert len(degraded) == 2
        assert degraded[0].transcript == ""
        assert degraded[0].ocr_texts == ["slide:frame_000001"]
        assert degraded[1].media_id == media3.id
        reloaded = list(
            (await db.scalars(select(MediaFile).where(MediaFile.id == media3.id))).all()
        )
        assert len(reloaded) == 1


@pytest.mark.asyncio
async def test_asr_retry_reuses_only_successful_chunks_across_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from frameproof_api.services.jobs import AnalysisWorker
    from frameproof_api.services.media import MediaService
    from frameproof_api.services.media_tools import MediaToolsService

    async def split(_video, folder, **kwargs):
        folder.mkdir(exist_ok=True)
        chunks = []
        for i in range(2):
            path = folder / f"{i}.mp3"
            path.write_bytes(bytes([i]))
            chunks.append(AudioChunk(i, i * 60_000, (i + 1) * 60_000, path))
        return chunks

    class Speech:
        def __init__(self):
            self.calls = []

        async def transcribe(self, audio_path):
            self.calls.append(audio_path.stem)
            if audio_path.stem == "1" and self.calls.count("1") == 1:
                raise RuntimeError("interrupted")
            return f"part {audio_path.stem}"

    monkeypatch.setattr("frameproof_api.services.pipeline.video_context.split_audio_chunks", split)
    monkeypatch.setattr("frameproof_api.services.media_tools.split_audio_chunks", split)
    speech = Speech()
    storage = LocalStorageBackend()
    async with get_session_factory()() as db:
        user = User(username="asr_resume", password_hash="unused")
        db.add(user)
        await db.flush()
        stored = await storage.save_bytes("videos/retry.mp4", b"data")
        media = MediaFile(
            user_id=user.id,
            filename="retry.mp4",
            storage_key=stored.storage_key,
            size_bytes=4,
            duration_ms=120_000,
        )
        db.add(media)
        await db.commit()
        builder = VideoContextBuilder(db, asr_client=speech, settings=Settings(ocr_enabled=False))
        with pytest.raises(RuntimeError, match="interrupted"):
            await builder.build(media)
        tools = MediaToolsService(db, asr_client=speech)
        assert await tools.execute_transcription(media) == "part 0\n\npart 1"
        assert sorted(speech.calls[:2]) == ["0", "1"]
        assert speech.calls[2:] == ["1"]
        changed = MediaToolsService(db, asr_client=speech, settings=Settings(asr_model="other"))
        await changed.execute_transcription(media)
        assert sorted(speech.calls[3:]) == ["0", "1"]
        cache = storage.root / "asr-cache" / str(media.id)
        for path in cache.iterdir():
            os.utime(path, (100, 100))
        await AnalysisWorker().cleanup_uploads()
        assert not list(cache.glob("*"))
        await tools.execute_transcription(media)
        assert len(speech.calls) == 7
        await MediaService(db).delete_media(user.id, media.id)
        assert not list(cache.glob("*"))
