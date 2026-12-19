"""In-memory adapter to the FrameProof retrieval stack. Accepts no answer labels."""

from collections import defaultdict
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.ext.asyncio import AsyncSession

from benchmarks.datasets.schema import Interval, Segment
from benchmarks.metrics.retrieval import K
from frameproof_api.config import Settings
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.rag import VideoChunk
from frameproof_api.services.pipeline.video_context import TranscriptPart, merge_to_segments
from frameproof_api.services.ranking import LexicalIndex
from frameproof_api.services.retrieval import HybridRetrievalService, tokenize_query
from frameproof_api.services.video_index import CHUNK_WINDOW_MS, _extractive

# Use code defaults only. Never load .env, credentials, models or the application database.
SETTINGS = Settings.model_construct(retrieval_use_llm=False, llm_api_key="")
METHODS = ("bm25", "frameproof_local")


@dataclass
class Video:
    source: str
    segments: list[VideoSegment]
    intervals: dict[int, Interval]
    chunks: list[VideoChunk]


def build_video(video_id: str, rows: list[Segment]) -> Video:
    media_id = uuid5(NAMESPACE_URL, video_id)
    if video_id.startswith("lecturebench:"):
        drafts = merge_to_segments(
            [TranscriptPart(s.start_ms, s.end_ms, s.transcript) for s in rows],
            [],
            duration_ms=max(s.end_ms for s in rows),
        )
    else:
        drafts = rows
    intervals = {}
    segments = []
    groups = defaultdict(list)
    starts = {s.start_ms for s in drafts}
    for s in sorted(drafts, key=lambda item: (item.start_ms, item.end_ms)):
        # Production uses start_ms as a unique key. Preserve nested annotations
        # with the same start by using an internal key, restored before scoring.
        key = s.start_ms
        if key in intervals:
            key += 1
            while key in starts or key in intervals:
                key += 1
            if key >= s.end_ms or key // CHUNK_WINDOW_MS != s.start_ms // CHUNK_WINDOW_MS:
                raise ValueError(f"cannot disambiguate start in {video_id}")
        intervals[key] = Interval(start_ms=s.start_ms, end_ms=s.end_ms)
        segment = VideoSegment(
            media_id=media_id,
            start_ms=key,
            end_ms=s.end_ms,
            transcript=s.transcript,
            ocr_texts=s.ocr_texts,
        )
        segments.append(segment)
        groups[key // CHUNK_WINDOW_MS * CHUNK_WINDOW_MS].append(segment)

    chunks = []
    for start, group in groups.items():
        summary = _extractive(group).summary
        chunks.append(
            VideoChunk(
                media_id=media_id,
                start_ms=start,
                end_ms=max(s.end_ms for s in group),
                summary=summary,
                keywords=tokenize_query(summary)[:16],
                embedding=None,
            )
        )
    return Video(
        "ASR" if video_id.startswith("lecturebench:") else "transcript", segments, intervals, chunks
    )


async def search(video: Video, question: str, method: str) -> tuple[list[dict], dict]:
    if method == "bm25":
        index = LexicalIndex({s.start_ms: s.transcript for s in video.segments})
        ranked = index.rank(question)
        trace = {
            "query_count": 1,
            "candidate_count": len(ranked),
            "route_count": 1,
            "reranker": "none",
            "model_calls": 0,
            "estimated_tokens": 0,
            "degraded": False,
        }
    elif method == "frameproof_local":
        # No engine bound. Unexpected SQL fails instead of touching a real database.
        async with AsyncSession() as session:
            service = HybridRetrievalService(session, settings=SETTINGS)
            scored = await service._score_segments(
                video.segments[0].media_id, video.segments, video.chunks, question
            )
            ranked = [(s.start_ms, value) for s, value in scored]
            trace = service.trace
    else:
        raise ValueError(f"unknown retrieval method {method}")
    return [
        {
            "rank": i,
            **video.intervals[key].model_dump(),
            "score": round(value, 6),
            "source": video.source,
        }
        for i, (key, value) in enumerate(ranked[:K], 1)
    ], trace
