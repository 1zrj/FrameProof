"""Request-scoped follow-up tools. Only server-selected L1 evidence can be cited."""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import EvidenceHitOut
from frameproof_api.services.ranking import LexicalIndex
from frameproof_api.services.storage import LocalStorageBackend
from frameproof_api.services.video_index import CHUNK_WINDOW_MS, IndexBuilder

if TYPE_CHECKING:
    from frameproof_api.services.retrieval import HybridRetrievalService

Time = Annotated[int, Field(ge=0, le=2_147_483_647)]
Phrase = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
FrameReader = Callable[[str], Awaitable[str | None]]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Search(Arguments):
    query: Phrase


class AtTime(Arguments):
    timestamp_ms: Time


class Detail(AtTime):
    offset: Time = 0


class Pair(Arguments):
    first_ms: Time
    second_ms: Time


class Claim(Arguments):
    claim: Phrase


TOOLS = {
    "searchEvidence": (Search, "Search ASR and OCR for a standalone video question."),
    "getSegmentDetail": (
        Detail,
        "Read original ASR/OCR at a time in ms. Continue with next_offset.",
    ),
    "getChapterSummary": (AtTime, "Navigate the chapter at a time in ms. Never cite its summary."),
    "inspectFrame": (
        AtTime,
        "Inspect nearest saved frame in this segment, with segment-level OCR.",
    ),
    "searchVisualEvidence": (Search, "Search only text visible on screen (OCR)."),
    "compareSegments": (Pair, "Compare original content at two distinct times in ms."),
    "verifyClaim": (
        Claim,
        "Check for verbatim support. Related hits alone do not establish truth.",
    ),
}
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema.model_json_schema(),
        },
    }
    for name, (schema, description) in TOOLS.items()
]


def timestamp(ms: int) -> str:
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}"


def excerpt(text: str, query: str) -> str:
    start = max(0, text.casefold().find(query.casefold()) - 60)
    return text[start : start + max(240, len(query) + 60)]


class FollowUpTools:
    def __init__(
        self,
        db: AsyncSession,
        media_id: uuid.UUID,
        retrieval: HybridRetrievalService,
        *,
        chapters: Sequence[dict[str, Any]] = (),
        read_frame: FrameReader | None = None,
    ):
        self.db = db
        self.media_id = media_id
        self.retrieval = retrieval
        self.chapters = chapters
        self.read_frame = read_frame
        self._descriptions: dict[str, str | None] = {}
        self.citations: dict[int, dict[str, Any]] = {}
        self.cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._segments: list[VideoSegment] | None = None
        self.calls: list[dict[str, Any]] = []
        self.vision_calls = 0

    async def __call__(self, query: str) -> list[EvidenceHitOut]:
        """Keep the original search callback interface for existing clients."""
        return await self.retrieval.search_evidence(self.media_id, query, limit=5)

    async def invoke(self, name: str, arguments: str) -> dict[str, Any]:
        # Only store known names, outcomes and server-provided times. No model arguments.
        call: dict[str, Any] = {
            "name": name if name in TOOLS else "unknown",
            "status": "error",
            "timestamps": [],
        }
        self.calls.append(call)
        if name not in TOOLS:
            return {"error": "Unknown tool"}
        try:
            args = TOOLS[name][0].model_validate_json(arguments)
        except ValidationError:
            return {"error": "Invalid arguments. Check required fields and millisecond timestamps."}
        result, cached = await self._cached_dispatch(name, args)
        if "error" not in result:
            items = [result, *result.get("hits", [])]
            items.extend(result.get(k, {}) for k in ("first", "second", "frame", "ocr"))
            call["timestamps"] = list(
                dict.fromkeys(item["start_ms"] for item in items if "start_ms" in item)
            )
            call["status"] = "cached" if cached else "ok"
            if result.get("hits") == []:
                call["status"] = "empty"
            elif result.get("status") in ("verbatim", "insufficient"):
                call["status"] = result["status"]
        return result

    async def _cached_dispatch(self, name: str, args: Arguments) -> tuple[dict[str, Any], bool]:
        key = (name, args.model_dump_json())
        cached = key in self.cache
        if not cached:
            self.cache[key] = await self._dispatch(name, args)
        return self.cache[key], cached

    async def _all(self) -> list[VideoSegment]:
        if self._segments is None:
            stmt = (
                select(VideoSegment)
                .where(VideoSegment.media_id == self.media_id)
                .order_by(VideoSegment.start_ms)
            )
            self._segments = list((await self.db.scalars(stmt)).all())
        return self._segments

    async def _at(self, ms: int) -> VideoSegment | None:
        return await self.db.scalar(
            select(VideoSegment)
            .where(
                VideoSegment.media_id == self.media_id,
                VideoSegment.start_ms <= ms,
                VideoSegment.end_ms > ms,
            )
            .order_by(VideoSegment.start_ms.desc())
            .limit(1)
        )

    def _cite(self, start: int, end: int, source: str, snippet: str) -> dict[str, Any]:
        item = {
            "start_ms": start,
            "end_ms": end,
            "timestamp": timestamp(start),
            "source": source,
            "snippet": snippet,
        }
        # A focused read can narrow a mixed retrieval hit to its actual source.
        previous = self.citations.get(start)
        if (
            not previous
            or source == "FRAME"
            or (previous["source"] != "FRAME" and source != "ASR+OCR")
        ):
            self.citations[start] = item
        return item

    async def _dispatch(self, name: str, args: Arguments) -> dict[str, Any]:
        if isinstance(args, Search):
            if name == "searchVisualEvidence":
                segments = await self._all()
                texts = {s.start_ms: "\n".join(s.ocr_texts) for s in segments if s.ocr_texts}
                ends = {s.start_ms: s.end_ms for s in segments}
                return {
                    "hits": [
                        self._cite(t, ends[t], "OCR", excerpt(texts[t], args.query))
                        for t, _ in LexicalIndex(texts).rank(args.query)[:5]
                    ]
                }
            return {
                "hits": [
                    self._cite(h.start_ms, h.end_ms, h.source, h.snippet)
                    for h in await self(args.query)
                ]
            }
        if isinstance(args, Claim):
            hits = []
            for s in await self._all():
                for source, text in [("ASR", s.transcript), *(("OCR", o) for o in s.ocr_texts)]:
                    if args.claim.casefold() in text.casefold():
                        hits.append(
                            self._cite(s.start_ms, s.end_ms, source, excerpt(text, args.claim))
                        )
                        break
                if len(hits) == 5:
                    break
            if hits:
                return {"status": "verbatim", "hits": hits}
            related, _ = await self._cached_dispatch("searchEvidence", Search(query=args.claim))
            return {"status": "insufficient", "hits": related["hits"]}
        if isinstance(args, Pair):
            a, b = await self._at(args.first_ms), await self._at(args.second_ms)
            if not a or not b or a.start_ms == b.start_ms:
                return {"error": "Choose two distinct existing segments."}
            return {"first": self._detail(a, 0), "second": self._detail(b, 0)}
        assert isinstance(args, AtTime)
        if name == "getChapterSummary":
            return await self._chapter(args.timestamp_ms)
        segment = await self._at(args.timestamp_ms)
        if segment is None:
            return {"error": "No segment at this time"}
        if isinstance(args, Detail):
            return self._detail(segment, args.offset)
        return await self._frame(segment, args.timestamp_ms)

    def _detail(self, s: VideoSegment, offset: int) -> dict[str, Any]:
        text = f"ASR: {s.transcript}\nOCR: " + "\n".join(s.ocr_texts)
        if offset >= len(text) or not (s.transcript.strip() or s.ocr_texts):
            return {"error": "No evidence at this offset"}
        source = ("ASR+OCR" if s.ocr_texts else "ASR") if s.transcript.strip() else "OCR"
        page = text[offset : offset + 2400]
        item = self._cite(s.start_ms, s.end_ms, source, page[:240])
        end = offset + len(page)
        return {**item, "text": page, "next_offset": end if end < len(text) else None}

    async def _chapter(self, ms: int) -> dict[str, Any]:
        chapter = next((c for c in self.chapters if c["start_ms"] <= ms < c["end_ms"]), None)
        start = chapter["start_ms"] if chapter else ms // CHUNK_WINDOW_MS * CHUNK_WINDOW_MS
        end = chapter["end_ms"] if chapter else start + CHUNK_WINDOW_MS
        segments = [s for s in await self._all() if start <= s.start_ms < end]
        if not segments:
            return {"error": "No chapter here"}
        builder = IndexBuilder(self.db, self.media_id, self.retrieval.settings, None)
        windows = await builder.local(segments, generate=False)
        return {
            "navigation_only": True,
            "title": chapter["title"] if chapter else windows[0].title,
            "start_ms": start,
            "end_ms": segments[-1].end_ms,
            "summary": "\n".join(w.summary for w in windows)[:1800],
            "segment_starts": [s.start_ms for s in segments[:40]],
        }

    async def _frame(self, s: VideoSegment, ms: int) -> dict[str, Any]:
        frames = []
        for key in s.evidence_frames:
            match = re.fullmatch(
                rf"evidence-frames/{self.media_id}/frame_(\d{{9,10}})_\d{{5,}}\.jpg", key
            )
            if match and s.start_ms <= int(match[1]) < s.end_ms:
                frames.append((int(match[1]), key))
        if not frames and not s.ocr_texts:
            return {"error": "No frame or OCR in this segment"}
        result: dict[str, Any] = {
            "frame_ms": None,
            "segment_ocr": [text[:400] for text in s.ocr_texts[:5]],
        }
        if frames:
            frame_ms, key = min(frames, key=lambda pair: abs(pair[0] - ms))
            result["frame_ms"] = frame_ms
            if self.read_frame:
                if key not in self._descriptions and len(self._descriptions) < 2:
                    self._descriptions[key] = await self.read_frame(key)
                description = self._descriptions.get(key)
                if description:
                    result["description"] = description[:600]
                    result["frame"] = self._cite(frame_ms, s.end_ms, "FRAME", description[:240])
        if s.ocr_texts:
            result["ocr"] = self._cite(s.start_ms, s.end_ms, "OCR", s.ocr_texts[0][:240])
        return result


def thumbnail(root: Path, key: str) -> bytes:
    path = LocalStorageBackend(root).resolve_path(key)
    with Image.open(path, formats=["JPEG"]) as image:
        image.thumbnail((960, 960))
        buffer = BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=85)
        return buffer.getvalue()


def grounded_answer(answer: str, tools: FollowUpTools) -> tuple[str, list[dict[str, Any]]]:
    """Allow only citations returned by this turn, never history or chapter summaries."""
    by_second = {c["start_ms"] // 1000: c for c in tools.citations.values()}
    cited: dict[int, dict[str, Any]] = {}

    def check(match: re.Match[str]) -> str:
        parts = [int(x) for x in match[1].split(":")]
        if any(x >= 60 for x in parts[1:]):
            return ""
        seconds = 0
        for x in parts:
            seconds = seconds * 60 + x
        if seconds not in by_second:
            return ""
        cited[seconds] = by_second[seconds]
        return f"[{timestamp(seconds * 1000)}]"

    text = re.sub(r"\[(\d{1,6}(?::\d{2}){1,2})\]", check, answer).strip()
    if not text or not cited:
        return "没有找到可核对的原始证据，请补充关键词或视频时间点。", []
    return text, list(cited.values())
