from __future__ import annotations

import asyncio
import logging
import math
import re
import uuid
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.models.rag import VideoChunk
from frameproof_api.schemas.analysis import EvidenceDetailOut, EvidenceHitOut, EvidenceSource
from frameproof_api.schemas.video_index import IndexNode, VideoIndex
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.ranking import CandidatePool, diversify, query_variants
from frameproof_api.services.reranking import DedicatedReranker, gate, needs_multi
from frameproof_api.services.video_index import CHUNK_WINDOW_MS, IndexBuilder, estimate_tokens

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 24_000
TOP_K_CHUNKS = 3

_EN_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


@runtime_checkable
class RetrievalModel(Protocol):
    async def rewrite_queries(self, query: str, count: int) -> tuple[list[str], int]: ...

    async def rerank_evidence(
        self,
        query: str,
        excerpts: Sequence[str],
    ) -> tuple[list[int], int]: ...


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
            max_retries=0,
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
            logger.warning("Embedding unavailable (%s)", type(exc).__name__)
            return None


def _validate_order(order: Sequence[int], count: int) -> None:
    if any(type(i) is not int for i in order) or sorted(order) != list(range(count)):
        raise ValueError("Expected a complete permutation")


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


def _segment_source(seg: VideoSegment) -> EvidenceSource:
    has_asr = bool((seg.transcript or "").strip())
    has_ocr = bool(seg.ocr_texts)
    if has_asr and has_ocr:
        return "ASR+OCR"
    if has_ocr:
        return "OCR"
    return "ASR"


def _make_snippet(seg: VideoSegment, query: str, max_len: int = 180) -> str:
    parts = [seg.transcript or ""]
    if seg.ocr_texts:
        parts.append("[画面] " + " / ".join(seg.ocr_texts))
    text = " ".join(parts).strip()
    pos = text.lower().find(query.strip().lower())
    if pos < 0:
        pos = next((text.lower().find(t) for t in tokenize_query(query) if t in text.lower()), 0)
    start = max(0, pos - max_len // 3)
    return (
        ("…" if start else "")
        + text[start : start + max_len]
        + ("…" if len(text) > start + max_len else "")
    )


def _raw_excerpt(seg: VideoSegment, query: str, limit: int) -> VideoSegment:
    """Keep a contiguous extract from the matching modality, without modifying ORM data."""
    sources = [seg.transcript or "", *(seg.ocr_texts or [])]
    terms = tokenize_query(query)

    def relevance(i: int) -> tuple[bool, float, int]:
        text = sources[i]
        return (
            bool(query) and query.lower() in text.lower(),
            lexical_score(terms, text),
            len(text),
        )

    channel = max(range(len(sources)), key=relevance)
    text = sources[channel]
    lowered = text.lower()
    hit = lowered.find(query.lower())
    if hit < 0:
        hit = next((lowered.find(t) for t in terms if t in lowered), 0)
    start = max(0, min(len(text) - limit, hit - limit // 3))
    excerpt = text[start : start + limit]
    return VideoSegment(
        id=seg.id,
        media_id=seg.media_id,
        start_ms=seg.start_ms,
        end_ms=seg.end_ms,
        transcript=excerpt if channel == 0 else "",
        ocr_texts=[excerpt] if channel else [],
        evidence_frames=seg.evidence_frames,
    )


def _spread(items: Sequence[int]) -> list[int]:
    """Even with a small evidence budget, include the edges and then fill the largest gaps."""
    if len(items) < 3:
        return list(items)
    result = [items[0], items[-1]]
    spans = [(0, len(items) - 1)]
    for left, right in spans:
        if right - left > 1:
            mid = (left + right) // 2
            result.append(items[mid])
            spans.extend(((left, mid), (mid, right)))
    return result


def _coverage_order(ranked: list[VideoSegment], index: VideoIndex) -> list[VideoSegment]:
    best = {}
    by_time = {}
    for seg in ranked:
        best.setdefault(seg.start_ms // CHUNK_WINDOW_MS * CHUNK_WINDOW_MS, seg)
        by_time[seg.start_ms] = seg
    # Reserve one high-ranked L1 source per chapter, then fill in uncovered windows.
    chapter_of = {s: ch.start_ms for ch in index.chapters for s in ch.segment_starts}
    chapter_best = {}
    for seg in ranked:
        chapter_best.setdefault(chapter_of[seg.start_ms], seg)
    picks = [by_time[min(by_time)], by_time[max(by_time)]]
    covered = {chapter_of[s.start_ms] for s in picks}
    picks += [chapter_best[t] for t in _spread(sorted(chapter_best)) if t not in covered]
    picks += [best[t] for t in _spread(sorted(best))]
    return list({s.start_ms: s for s in picks + ranked}.values())


class HybridRetrievalService:
    """5-minute chunking + pgvector HNSW semantic/lexical hybrid search with graceful fallback."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        embedder: EmbeddingClient | None = None,
        model: RetrievalModel | None = None,
        reranker: DedicatedReranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.embedder: EmbeddingClient = embedder or OpenAIEmbeddingClient(self.settings)
        self.model = model if self.settings.retrieval_use_llm else None
        if self.model is None and self.settings.retrieval_use_llm and self.settings.llm_api_key:
            self.model = OpenAICompatibleLlmClient(self.settings)
        self.reranker = reranker
        if self.reranker is None and isinstance(self.model, DedicatedReranker):
            self.reranker = self.model
        self._short_video = False
        self.trace: dict[str, Any] = {
            "strategy": "direct",
            "bge_calls": 0,
            "bge_tokens": 0,
            "llm_rerank_calls": 0,
            "query_count": 0,
            "rewrite_count": 0,
            "dense_queries": 0,
            "dense_hits": 0,
            "candidate_count": 0,
            "route_count": 0,
            "model_calls": 0,
            "estimated_tokens": 0,
            "reranker": "none",
            "degraded": False,
        }
        self._matches: dict[int, str] = {}
        self._rewrite_attempted = False
        self._rerank_attempted = False
        self._skip_window_embeddings = False

    async def _embed(self, text: str) -> list[float] | None:
        try:
            async with asyncio.timeout(self.settings.retrieval_model_timeout_seconds):
                vec = await self.embedder.embed(text)
            if vec is not None and (
                len(vec) != 1024 or not all(math.isfinite(x) for x in vec) or not any(vec)
            ):
                raise ValueError("Invalid vector for video_chunks")
            if vec is None:
                self.trace["degraded"] = True
            return vec
        except Exception as exc:
            self.trace["degraded"] = True
            logger.warning("Falling back to lexical retrieval (%s)", type(exc).__name__)
            return None

    async def ensure_chunks(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
        windows: Sequence[IndexNode] = (),
    ) -> list[VideoChunk]:
        if not segments:
            return []
        if not windows:
            # Interactive search can reuse the semantic cache without generating summaries.
            windows = await IndexBuilder(self.db, media_id, self.settings, None).local(
                segments, generate=False
            )
        model_name = self.settings.embedding_model
        stmt = (
            select(VideoChunk)
            .where(
                VideoChunk.media_id == media_id,
                VideoChunk.embedding_model == model_name,
                VideoChunk.start_ms.in_([w.start_ms for w in windows]),
            )
            .order_by(VideoChunk.start_ms)
        )
        existing = {row.start_ms: row for row in (await self.db.scalars(stmt)).all()}
        changes = []
        for window in windows:
            old = existing.get(window.start_ms)
            summary = window.summary if window.fallback else f"{window.title} — {window.summary}"
            keywords = window.keywords or tokenize_query(summary)[:16]
            unchanged = (
                old
                and old.summary == summary
                and old.keywords == keywords
                and old.end_ms == window.end_ms
            )
            if unchanged and old.embedding is not None:
                continue
            vec = None
            if not self._skip_window_embeddings:
                vec = await self._embed(f"{summary}\n{' '.join(keywords)}")
                # Avoid one timeout per remaining window. Query variants fail independently.
                self._skip_window_embeddings = vec is None
            if unchanged and vec is None:
                continue
            changes.append(
                dict(
                    media_id=media_id,
                    start_ms=window.start_ms,
                    end_ms=window.end_ms,
                    summary=summary,
                    keywords=keywords,
                    embedding_model=model_name,
                    embedding=vec,
                )
            )
        if changes:
            upsert = insert(VideoChunk).values(changes)
            await self.db.execute(
                upsert.on_conflict_do_update(
                    index_elements=["media_id", "start_ms", "embedding_model"],
                    set_={
                        k: getattr(upsert.excluded, k)
                        for k in ("end_ms", "summary", "keywords", "embedding")
                    },
                )
            )
            await self.db.commit()
            return list(
                (await self.db.scalars(stmt.execution_options(populate_existing=True))).all()
            )
        return list(existing.values())

    async def select_segments_for_goal(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
        query: str,
        *,
        index: VideoIndex | None = None,
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> list[VideoSegment]:
        if not segments:
            return []
        ordered = sorted(segments, key=lambda s: s.start_ms)
        self._matches.clear()
        if not (index and index.windows):
            direct = self._trim_to_char_budget(ordered, max_chars=max_chars, query=query)
            # A shortened excerpt is a different object even if every timestamp survived.
            if direct == ordered:
                return direct

        chunks = await self.ensure_chunks(media_id, ordered, index.windows if index else ())
        scored_segments = await self._score_segments(media_id, ordered, chunks, query)
        selected = [seg for seg, _ in scored_segments]
        if index and index.chapters:
            # Keep chapter coverage even when only one window matches the query.
            anchors = {fact.segment_start_ms for w in index.windows for fact in w.key_facts}
            seen = {s.start_ms for s in selected}
            remaining = (s for s in ordered if s.start_ms not in seen)
            selected.extend(sorted(remaining, key=lambda s: s.start_ms not in anchors))
            selected = _coverage_order(selected, index)
        elif not selected:
            # An analysis still needs representative context if retrieval found no matches.
            selected = [ordered[i] for i in _spread(range(len(ordered)))]
        elif self.settings.retrieval_neighbors:
            selected = self._with_neighbors(selected, ordered)
        trimmed = self._trim_to_char_budget(selected, max_chars=max_chars, query=query)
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

        # Preserve targeted evidence even when a long opening fills the context.
        merged = sorted(
            chosen.values(),
            key=lambda s: (
                not any(s.start_ms <= ts < s.end_ms for ts in required_timestamps),
                s in prior_segments,
            ),
        )
        kept = self._trim_to_char_budget(merged, max_chars=max_chars, query=goal)
        return sorted(kept, key=lambda s: s.start_ms)

    async def search_evidence(
        self,
        media_id: uuid.UUID,
        query: str,
        *,
        limit: int = 8,
    ) -> list[EvidenceHitOut]:
        if not query.strip() or limit < 1:
            return []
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
            hits.append(
                EvidenceHitOut(
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    source=_segment_source(seg),
                    score=round(score, 4),
                    snippet=_make_snippet(seg, self._matches.get(seg.start_ms, query)),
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

    def _with_neighbors(
        self,
        ranked: Sequence[VideoSegment],
        ordered: Sequence[VideoSegment],
    ) -> list[VideoSegment]:
        positions = {s.start_ms: i for i, s in enumerate(ordered)}
        result = {}
        for seg in ranked:
            result[seg.start_ms] = seg
            i = positions[seg.start_ms]
            left, right = i, i
            for _ in range(self.settings.retrieval_neighbors):
                if left and ordered[left - 1].end_ms >= ordered[left].start_ms:
                    left -= 1
                    result[ordered[left].start_ms] = ordered[left]
                if (
                    right + 1 < len(ordered)
                    and ordered[right].end_ms >= ordered[right + 1].start_ms
                ):
                    right += 1
                    result[ordered[right].start_ms] = ordered[right]
        return list(result.values())

    async def _use_cascade(self, media_id: uuid.UUID, segments: Sequence[VideoSegment]) -> bool:
        if self.settings.retrieval_strategy == "full" or not self.model or not self.reranker:
            return False
        duration = await self.db.scalar(
            select(MediaFile.duration_ms).where(MediaFile.id == media_id)
        )
        if not duration:
            duration = max((s.end_ms for s in segments), default=0)
        self.trace["duration_ms"] = duration
        return 0 < duration < self.settings.retrieval_long_video_minutes * 60_000

    async def _queries(self, query: str) -> list[str]:
        limit = self.settings.retrieval_query_limit
        if self._short_video and not needs_multi(query):
            return query_variants(query, [], 1)
        # A service instance is scoped to one job or request, including repeat tool calls.
        if (
            self.model
            and limit > 1
            and not self._rewrite_attempted
            and (self._short_video or len(query) >= 8 or "?" in query or "？" in query)
        ):
            self._rewrite_attempted = True
            self.trace["model_calls"] += 1
            try:
                async with asyncio.timeout(self.settings.retrieval_model_timeout_seconds):
                    rewrites, cost = await self.model.rewrite_queries(query, limit - 1)
                self.trace["estimated_tokens"] += cost
                self.trace["rewrite_count"] += len(rewrites)
                return query_variants(query, rewrites, limit)
            except Exception as exc:
                self.trace["degraded"] = True
                logger.warning("Using local query variants (%s)", type(exc).__name__)
        return query_variants(query, [], limit)

    async def _rerank(
        self,
        query: str,
        scores: dict[int, float],
        by_time: dict[int, VideoSegment],
    ) -> None:
        if not scores:
            return
        if self.trace["reranker"] == "none":
            self.trace["reranker"] = "local"
        if not self.model or self._rerank_attempted or len(scores) < 2:
            return
        self._rerank_attempted = True
        head = list(scores)[: self.settings.retrieval_rerank_limit]
        excerpts = [_make_snippet(by_time[t], self._matches.get(t, query), 350) for t in head]
        order = list(range(len(head)))
        if self._short_video and self.reranker:
            self.trace["bge_calls"] += 1
            try:
                async with asyncio.timeout(self.settings.retrieval_model_timeout_seconds):
                    ranked, tokens, relevance = await self.reranker.rank_with_scores(
                        query, excerpts
                    )
                _validate_order(ranked, len(head))
                if len(relevance) != len(head) or not all(0 <= x <= 1 for x in relevance):
                    raise ValueError("Invalid BGE scores")
                self.trace["gate"] = gate(query, ranked[0], relevance[0], relevance[1])
                self.trace["bge_tokens"] += tokens
                self.trace["reranker"] = "bge"
                order = ranked
            except Exception as exc:
                self.trace["gate"] = "bge_failed"
                self.trace["degraded"] = True
                logger.warning("Falling back to LLM reranking (%s)", type(exc).__name__)

        if self.trace.get("gate") != "skip":
            self.trace["model_calls"] += 1
            self.trace["llm_rerank_calls"] += 1
            try:
                async with asyncio.timeout(self.settings.retrieval_model_timeout_seconds):
                    refined, cost = await self.model.rerank_evidence(
                        query, [excerpts[i] for i in order]
                    )
                self.trace["estimated_tokens"] += cost
                _validate_order(refined, len(head))
                order = [order[i] for i in refined]
                self.trace["reranker"] = "model"
            except Exception as exc:
                self.trace["degraded"] = True
                logger.warning("Keeping %s order (%s)", self.trace["reranker"], type(exc).__name__)
                if self.trace["reranker"] != "bge":
                    return
        # Reassign the head's relevance range by rank, preserving its lead over the tail.
        floor = scores[head[-1]]
        for rank, i in enumerate(order):
            scores[head[i]] = 1.0 - (1.0 - floor) * rank / len(head)

    async def _score_segments(
        self,
        media_id: uuid.UUID,
        segments: Sequence[VideoSegment],
        chunks: Sequence[VideoChunk],
        query: str,
    ) -> list[tuple[VideoSegment, float]]:
        by_time = {s.start_ms: s for s in segments}
        texts = {
            s.start_ms: " ".join([s.transcript or "", *(s.ocr_texts or [])]).strip()
            for s in segments
        }
        windows: dict[int, list[int]] = defaultdict(list)
        for start, text in texts.items():
            if text:
                windows[start // CHUNK_WINDOW_MS * CHUNK_WINDOW_MS].append(start)
        summaries = {c.start_ms: f"{c.summary} {' '.join(c.keywords or [])}" for c in chunks}
        pool = CandidatePool(texts, summaries, windows, self.settings.retrieval_candidate_limit)
        self._short_video = await self._use_cascade(media_id, segments)
        self.trace["strategy"] = (
            "cascade" if self._short_video else ("full" if self.model else "local")
        )
        queries = await self._queries(query.strip())
        chunk_ids = [c.id for c in chunks if c.embedding is not None]
        vectors = await asyncio.gather(*(self._embed(q) for q in queries)) if chunk_ids else []
        for i, variant in enumerate(queries):
            dense = []
            if vectors and (vector := vectors[i]) is not None:
                distance = VideoChunk.embedding.cosine_distance(vector)
                rows = await self.db.execute(
                    select(VideoChunk.start_ms, distance)
                    .where(
                        VideoChunk.media_id == media_id,
                        VideoChunk.id.in_(chunk_ids),
                        VideoChunk.embedding.is_not(None),
                    )
                    .order_by(distance.asc(), VideoChunk.start_ms)
                    .limit(TOP_K_CHUNKS)
                )
                dense = [(t, 1.0 - dist) for t, dist in rows if dist is not None and dist < 1.0]
                self.trace["dense_queries"] += 1
                self.trace["dense_hits"] += len(dense)
            pool.add(variant, dense)

        scores = pool.ranked(query.strip())
        self._matches = pool.matches
        self.trace["query_count"] += len(queries)
        self.trace["route_count"] += len(pool.routes)
        self.trace["candidate_count"] += len(scores)
        await self._rerank(query, scores, by_time)
        order = diversify(scores, texts, weight=self.settings.retrieval_mmr_weight)
        return [(by_time[t], scores[t]) for t in order]

    def _trim_to_char_budget(
        self,
        segments: Sequence[VideoSegment],
        *,
        max_chars: int,
        query: str,
    ) -> list[VideoSegment]:
        kept: list[VideoSegment] = []
        used = 0
        used_tokens = 0
        slots = max(1, min(3, len(segments)))
        token_limit = self.settings.index_input_tokens
        for seg in segments:
            text = (seg.transcript or "") + " | ".join(seg.ocr_texts or [])
            seg_len = len(text) + 96
            cost = estimate_tokens(text) + 40
            if seg_len > max_chars or cost > token_limit:
                limit = max(1, min(max_chars // slots - 96, token_limit // slots - 40))
                seg = _raw_excerpt(seg, self._matches.get(seg.start_ms, query), limit)
                seg_len, cost = limit + 96, limit + 40
            if kept and (used + seg_len > max_chars or used_tokens + cost > token_limit):
                continue
            kept.append(seg)
            used += seg_len
            used_tokens += cost
        return kept
