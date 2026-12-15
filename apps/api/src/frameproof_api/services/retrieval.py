from __future__ import annotations

import logging
import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.rag import VideoChunk
from frameproof_api.schemas.analysis import EvidenceDetailOut, EvidenceHitOut, EvidenceSource

logger = logging.getLogger(__name__)

CHUNK_WINDOW_MS = 5 * 60_000  # 5-minute hierarchical chunks
SHORT_VIDEO_THRESHOLD_MS = 5 * 60_000
MAX_CONTEXT_CHARS = 24_000
TOP_K_CHUNKS = 3

_EN_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


class EmbeddingClient(Protocol):
    async def embed(self, text: str) -> list[float] | None: ...


class OpenAIEmbeddingClient:
    """OpenAI-compatible embedding client (e.g. BAAI/bge-m3) with graceful None fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client

    async def embed(self, text: str) -> list[float] | None:
        if not text.strip():
            return None
        if self._client is None and not self.settings.llm_api_key:
            return None
        client = self._client or AsyncOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            timeout=min(30, self.settings.llm_timeout_seconds),
            max_retries=1,
        )
        try:
            resp = await client.embeddings.create(
                model=self.settings.embedding_model,
                input=text[:4000],
            )
            vec = list(resp.data[0].embedding)
            if len(vec) != self.settings.embedding_dim:
                logger.warning(
                    "Embedding dimension mismatch (%d != %d); falling back to lexical retrieval.",
                    len(vec),
                    self.settings.embedding_dim,
                )
                return None
            return vec
        except Exception as exc:
            logger.warning("Embedding call failed, falling back to lexical retrieval: %s", exc)
            return None


def tokenize_query(text: str) -> list[str]:
    """Extract English alphanumeric words + CJK 2-grams (capped at 24 terms)."""
    lowered = text.lower()
    seen: list[str] = []
    for tok in _EN_TOKEN_RE.findall(lowered):
        if tok not in seen:
            seen.append(tok)
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            if run not in seen:
                seen.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in seen:
                    seen.append(bg)
    return seen[:24]


def lexical_score(terms: Sequence[str], haystack: str) -> float:
    if not terms or not haystack:
        return 0.0
    lower = haystack.lower()
    hits = sum(1 for t in terms if t in lower)
    return hits / len(terms)


def cosine_similarity(vec_a: Sequence[float] | None, vec_b: Sequence[float] | None) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


@dataclass(frozen=True, slots=True)
class _ChunkDraft:
    start_ms: int
    end_ms: int
    summary: str
    keywords: list[str]


def build_chunk_drafts(segments: Sequence[VideoSegment]) -> list[_ChunkDraft]:
    """Group 60s segments into 5-minute hierarchical chunks with compact summaries & keywords."""
    buckets: dict[int, list[VideoSegment]] = {}
    for seg in segments:
        bucket_start = (seg.start_ms // CHUNK_WINDOW_MS) * CHUNK_WINDOW_MS
        buckets.setdefault(bucket_start, []).append(seg)

    drafts: list[_ChunkDraft] = []
    for start_ms in sorted(buckets):
        group = sorted(buckets[start_ms], key=lambda s: s.start_ms)
        end_ms = max(s.end_ms for s in group)
        raw_parts: list[str] = []
        for s in group:
            if s.transcript:
                raw_parts.append(s.transcript)
            if s.ocr_texts:
                raw_parts.append(" ".join(s.ocr_texts))
        combined = " ".join(raw_parts).strip()
        summary = combined[:480]
        keywords = tokenize_query(combined)[:16]
        drafts.append(
            _ChunkDraft(
                start_ms=start_ms,
                end_ms=end_ms,
                summary=summary,
                keywords=keywords,
            )
        )
    return drafts


def _segment_source(seg: VideoSegment) -> EvidenceSource:
    has_asr = bool((seg.transcript or "").strip())
    has_ocr = bool(seg.ocr_texts)
    if has_asr and has_ocr:
        return "ASR+OCR"
    if has_ocr:
        return "OCR"
    return "ASR"


def _make_snippet(seg: VideoSegment, max_len: int = 180) -> str:
    parts: list[str] = []
    if seg.transcript and seg.transcript.strip():
        parts.append(seg.transcript.strip())
    if seg.ocr_texts:
        parts.append("[画面] " + " / ".join(seg.ocr_texts[:2]))
    text = " ".join(parts).strip()
    return text[:max_len] + ("…" if len(text) > max_len else "")


class HybridRetrievalService:
    """5-minute chunking + pgvector HNSW semantic/lexical hybrid search with graceful fallback."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        embedder: EmbeddingClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.embedder: EmbeddingClient = embedder or OpenAIEmbeddingClient(self.settings)

    async def ensure_chunks(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
    ) -> list[VideoChunk]:
        if not segments:
            return []
        model_name = self.settings.embedding_model
        existing = list(
            (
                await self.db.scalars(
                    select(VideoChunk)
                    .where(
                        VideoChunk.media_id == media_id,
                        VideoChunk.embedding_model == model_name,
                    )
                    .order_by(VideoChunk.start_ms.asc())
                )
            ).all()
        )
        if existing:
            return existing

        drafts = build_chunk_drafts(segments)
        rows: list[VideoChunk] = []
        for draft in drafts:
            embed_input = f"{draft.summary}\n{' '.join(draft.keywords)}".strip()
            vec = await self.embedder.embed(embed_input)
            rows.append(
                VideoChunk(
                    media_id=media_id,
                    start_ms=draft.start_ms,
                    end_ms=draft.end_ms,
                    summary=draft.summary,
                    keywords=draft.keywords,
                    embedding_model=model_name,
                    embedding=vec,
                )
            )
        self.db.add_all(rows)
        await self.db.commit()
        return list(
            (
                await self.db.scalars(
                    select(VideoChunk)
                    .where(
                        VideoChunk.media_id == media_id,
                        VideoChunk.embedding_model == model_name,
                    )
                    .order_by(VideoChunk.start_ms.asc())
                )
            ).all()
        )

    async def select_segments_for_goal(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
        query: str,
        *,
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> list[VideoSegment]:
        if not segments:
            return []
        ordered = sorted(segments, key=lambda s: s.start_ms)
        if ordered[-1].end_ms <= SHORT_VIDEO_THRESHOLD_MS:
            return self._trim_to_char_budget(ordered, max_chars=max_chars)

        chunks = await self.ensure_chunks(media_id, ordered)
        scored_segments = await self._score_segments(media_id, ordered, chunks, query)
        selected = [seg for seg, _ in scored_segments]
        trimmed = self._trim_to_char_budget(selected, max_chars=max_chars)
        return sorted(trimmed, key=lambda s: s.start_ms)

    async def refine_for_critique(
        self,
        media_id: uuid.UUID,
        all_segments: Sequence[VideoSegment],
        prior_segments: Sequence[VideoSegment],
        *,
        goal: str,
        required_timestamps: Sequence[int],
        missing_requirements: Sequence[str],
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> list[VideoSegment]:
        """Targeted Round-2 re-retrieval: expand ±60s around required timestamps + missing gaps."""
        chosen: dict[int, VideoSegment] = {s.start_ms: s for s in prior_segments}

        for ts in required_timestamps:
            for seg in all_segments:
                window = max(60_000, seg.end_ms - seg.start_ms)
                if seg.start_ms - window <= ts <= seg.end_ms + window:
                    chosen[seg.start_ms] = seg

        if missing_requirements:
            refinement_query = f"{goal} {' '.join(missing_requirements)}"
            extra = await self.select_segments_for_goal(
                media_id,
                all_segments,
                refinement_query,
                max_chars=max_chars,
            )
            for seg in extra:
                chosen[seg.start_ms] = seg

        merged = sorted(chosen.values(), key=lambda s: s.start_ms)
        return self._trim_to_char_budget(merged, max_chars=max_chars)

    async def search_evidence(
        self,
        media_id: uuid.UUID,
        query: str,
        *,
        limit: int = 8,
    ) -> list[EvidenceHitOut]:
        segments = list(
            (
                await self.db.scalars(
                    select(VideoSegment)
                    .where(VideoSegment.media_id == media_id)
                    .order_by(VideoSegment.start_ms.asc())
                )
            ).all()
        )
        if not segments:
            return []

        chunks = await self.ensure_chunks(media_id, segments)
        scored = await self._score_segments(media_id, segments, chunks, query)

        hits: list[EvidenceHitOut] = []
        for seg, score in scored:
            if score <= 0.05 and len(hits) > 0:
                continue
            hits.append(
                EvidenceHitOut(
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    source=_segment_source(seg),
                    score=round(score, 4),
                    snippet=_make_snippet(seg),
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def get_evidence_detail(
        self,
        media_id: uuid.UUID,
        start_ms: int,
    ) -> EvidenceDetailOut:
        seg = await self.db.scalar(
            select(VideoSegment).where(
                VideoSegment.media_id == media_id,
                VideoSegment.start_ms == start_ms,
            )
        )
        if seg is None:
            raise AppError(404, "EVIDENCE_NOT_FOUND", "Evidence segment not found.")
        return EvidenceDetailOut(
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            transcript=seg.transcript or "",
            ocr_texts=list(seg.ocr_texts or []),
            evidence_frames=list(seg.evidence_frames or []),
        )

    async def _score_segments(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
        chunks: Sequence[VideoChunk],
        query: str,
    ) -> list[tuple[VideoSegment, float]]:
        terms = tokenize_query(query)
        query_vec = await self.embedder.embed(query)

        # Try PostgreSQL pgvector cosine similarity first when query vector is available
        pg_chunk_scores: dict[uuid.UUID, float] = {}
        if query_vec is not None and any(c.embedding is not None for c in chunks):
            distance_expr = VideoChunk.embedding.cosine_distance(query_vec)
            rows = (
                await self.db.execute(
                    select(VideoChunk.id, distance_expr.label("dist"))
                    .where(
                        VideoChunk.media_id == media_id,
                        VideoChunk.embedding.is_not(None),
                    )
                    .order_by(distance_expr.asc())
                    .limit(TOP_K_CHUNKS * 2)
                )
            ).all()
            for chunk_id, dist in rows:
                pg_chunk_scores[chunk_id] = max(0.0, 1.0 - float(dist))

        # Score chunks: 0.60 semantic + 0.25 summary/keyword lexical + 0.15 OCR lexical
        chunk_ranked: list[tuple[VideoChunk, float]] = []
        for chunk in chunks:
            sem = pg_chunk_scores.get(chunk.id)
            if sem is None and query_vec is not None and chunk.embedding is not None:
                sem = cosine_similarity(query_vec, list(chunk.embedding))
            sem_score = sem or 0.0

            kw_text = f"{chunk.summary} {' '.join(chunk.keywords or [])}"
            lex_text = lexical_score(terms, kw_text)
            chunk_segs = [
                s for s in segments if s.start_ms >= chunk.start_ms and s.start_ms < chunk.end_ms
            ]
            ocr_blob = " ".join(" ".join(s.ocr_texts or []) for s in chunk_segs)
            ocr_lex = lexical_score(terms, ocr_blob)

            if query_vec is not None and (pg_chunk_scores or chunk.embedding is not None):
                total = 0.60 * sem_score + 0.25 * lex_text + 0.15 * ocr_lex
            else:
                # Pure lexical fallback weight redistribution when vector is unavailable
                total = 0.65 * lex_text + 0.35 * ocr_lex
            chunk_ranked.append((chunk, total))

        chunk_ranked.sort(key=lambda pair: pair[1], reverse=True)
        top_chunks = chunk_ranked[:TOP_K_CHUNKS]
        chunk_score_by_window = {c.start_ms: sc for c, sc in top_chunks}

        # Score individual segments: 0.55 chunk + 0.25 ASR lexical + 0.20 OCR lexical
        scored_segs: list[tuple[VideoSegment, float]] = []
        for seg in segments:
            bucket = (seg.start_ms // CHUNK_WINDOW_MS) * CHUNK_WINDOW_MS
            c_score = chunk_score_by_window.get(bucket, 0.0)
            asr_lex = lexical_score(terms, seg.transcript or "")
            ocr_lex = lexical_score(terms, " ".join(seg.ocr_texts or []))
            final = 0.55 * c_score + 0.25 * asr_lex + 0.20 * ocr_lex
            scored_segs.append((seg, final))

        scored_segs.sort(key=lambda pair: (-pair[1], pair[0].start_ms))
        return scored_segs

    def _trim_to_char_budget(
        self,
        segments: Sequence[VideoSegment],
        *,
        max_chars: int,
    ) -> list[VideoSegment]:
        kept: list[VideoSegment] = []
        used = 0
        for seg in segments:
            seg_len = len(seg.transcript or "") + sum(len(t) for t in (seg.ocr_texts or [])) + 48
            if used + seg_len > max_chars and kept:
                break
            kept.append(seg)
            used += seg_len
        return kept
