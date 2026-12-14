from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from pathlib import Path

from frameproof_api.config import get_settings

_SHOWINFO_PTS_RE = re.compile(r"\bn:\s*(\d+)\b.*?\bpts_time:\s*([0-9]+(?:\.[0-9]+)?)")
_CHUNK_INDEX_RE = re.compile(r"(\d+)")

_media_semaphore: asyncio.Semaphore | None = None


def _get_semaphore() -> asyncio.Semaphore:
    global _media_semaphore
    if _media_semaphore is None:
        _media_semaphore = asyncio.Semaphore(max(1, get_settings().media_process_concurrency))
    return _media_semaphore


@dataclass(frozen=True, slots=True)
class AudioChunk:
    index: int
    start_ms: int
    end_ms: int
    path: Path


@dataclass(frozen=True, slots=True)
class ExtractedFrame:
    index: int
    timestamp_ms: int
    path: Path


async def _run_subprocess(
    args: list[str],
    *,
    timeout_seconds: float,
) -> tuple[int, str, str]:
    async with _get_semaphore():
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            raise TimeoutError(f"Command timed out after {timeout_seconds}s: {args[0]}") from None

        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )


async def probe_duration_ms(
    video_path: Path,
    *,
    ffprobe_bin: str | None = None,
    ignore_missing: bool = False,
    timeout_seconds: float = 30.0,
) -> int | None:
    binary = ffprobe_bin or get_settings().ffprobe_bin
    cmd = [
        binary,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        code, stdout, stderr = await _run_subprocess(cmd, timeout_seconds=timeout_seconds)
    except FileNotFoundError:
        if ignore_missing:
            return None
        raise RuntimeError(
            f"ffprobe binary '{binary}' not found. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`)."
        ) from None

    if code != 0:
        if ignore_missing:
            return None
        raise RuntimeError(f"ffprobe failed (exit {code}): {stderr.strip()}")

    raw = stdout.strip()
    if not raw or raw == "N/A":
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return max(0, int(round(seconds * 1000)))


async def split_audio_chunks(
    video_path: Path,
    out_dir: Path,
    *,
    segment_seconds: int = 60,
    duration_ms: int | None = None,
    ffmpeg_bin: str | None = None,
    timeout_seconds: float = 900.0,
) -> list[AudioChunk]:
    """Extract mono 16kHz MP3 audio split into fixed 60-second chunks for ASR."""
    binary = ffmpeg_bin or get_settings().ffmpeg_bin
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%05d.mp3"
    cmd = [
        binary,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "libmp3lame",
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-reset_timestamps",
        "1",
        str(pattern),
    ]
    try:
        code, _, stderr = await _run_subprocess(cmd, timeout_seconds=timeout_seconds)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"ffmpeg binary '{binary}' not found. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`)."
        ) from exc

    if code != 0:
        raise RuntimeError(f"ffmpeg audio split failed (exit {code}): {stderr.strip()}")

    files = sorted(out_dir.glob("chunk_*.mp3"), key=_numeric_stem_key)
    segment_ms = segment_seconds * 1000
    chunks: list[AudioChunk] = []
    for idx, path in enumerate(files):
        start_ms = idx * segment_ms
        end_ms = start_ms + segment_ms
        if duration_ms is not None and duration_ms > start_ms:
            end_ms = min(end_ms, duration_ms)
        chunks.append(AudioChunk(index=idx, start_ms=start_ms, end_ms=end_ms, path=path))
    return chunks


def build_keyframe_filter(
    duration_ms: int | None,
    *,
    max_frames: int = 5000,
    scene_threshold: float = 0.35,
    periodic_seconds: int = 30,
) -> str:
    """Build FFmpeg video filter combining scene-change detection and periodic fallback.

    Dynamic `spacing` spreads the `max_frames` budget across fast-cut videos while
    `periodic` guarantees at least one frame every 30s on static slides/blackboards.
    """
    safe_max = max(1, max_frames)
    if duration_ms and duration_ms > 0:
        spacing = max(1, math.ceil((duration_ms / 1000.0) / safe_max))
    else:
        spacing = 1
    periodic = max(periodic_seconds, spacing)
    return (
        f"select=eq(n\\,0)"
        f"+gt(scene\\,{scene_threshold})*gte(t-prev_selected_t\\,{spacing})"
        f"+gte(t-prev_selected_t\\,{periodic}),"
        f"scale=w=min(1920\\,iw):h=min(1080\\,ih):force_original_aspect_ratio=decrease,"
        f"showinfo"
    )


def parse_showinfo_timestamps(stderr_text: str) -> dict[int, int]:
    """Parse frame index -> timestamp_ms pairs emitted by FFmpeg's showinfo filter."""
    result: dict[int, int] = {}
    for line in stderr_text.splitlines():
        match = _SHOWINFO_PTS_RE.search(line)
        if match:
            frame_idx = int(match.group(1))
            pts_seconds = float(match.group(2))
            result[frame_idx] = max(0, int(round(pts_seconds * 1000)))
    return result


async def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    *,
    duration_ms: int | None = None,
    max_frames: int | None = None,
    ffmpeg_bin: str | None = None,
    timeout_seconds: float = 900.0,
) -> list[ExtractedFrame]:
    settings = get_settings()
    binary = ffmpeg_bin or settings.ffmpeg_bin
    frame_limit = max(1, max_frames or settings.media_max_frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "frame_%06d.jpg"
    vf = build_keyframe_filter(duration_ms, max_frames=frame_limit)

    cmd = [
        binary,
        "-y",
        "-hide_banner",
        "-loglevel",
        "info",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-fps_mode",
        "vfr",
        "-frames:v",
        str(frame_limit),
        "-q:v",
        "3",
        str(pattern),
    ]
    try:
        code, _, stderr = await _run_subprocess(cmd, timeout_seconds=timeout_seconds)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"ffmpeg binary '{binary}' not found. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`)."
        ) from exc

    if code != 0:
        raise RuntimeError(f"ffmpeg keyframe extraction failed (exit {code}): {stderr[-500:]}")

    pts_map = parse_showinfo_timestamps(stderr)
    files = sorted(out_dir.glob("frame_*.jpg"), key=_numeric_stem_key)
    total = len(files)
    frames: list[ExtractedFrame] = []
    for idx, path in enumerate(files):
        if idx in pts_map:
            ts_ms = pts_map[idx]
        elif duration_ms and total > 1:
            ts_ms = int(round((idx / (total - 1)) * duration_ms))
        else:
            ts_ms = idx * 30_000
        frames.append(ExtractedFrame(index=idx, timestamp_ms=ts_ms, path=path))
    return frames


def _numeric_stem_key(path: Path) -> tuple[int, str]:
    match = _CHUNK_INDEX_RE.search(path.stem)
    return (int(match.group(1)) if match else 0, path.name)
