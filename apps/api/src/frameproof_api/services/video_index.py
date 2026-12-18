"""Adaptive hierarchical index. Generated nodes are navigation hints, never evidence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.rag import VideoIndexNode
from frameproof_api.schemas.video_index import Chapter, IndexNode, Summary, VideoIndex

logger = logging.getLogger(__name__)
CHUNK_WINDOW_MS = 300_000


class IndexModel(Protocol):
    async def summarize_index(self, level: str, source: str) -> tuple[Summary, int]: ...


@dataclass
class IndexCache:
    db: AsyncSession
    media_id: uuid.UUID
    settings: Settings

    def key(self, level: str, source: str) -> str:
        spec = [
            level,
            self.settings.llm_base_url,
            self.settings.llm_model,
            self.settings.index_prompt_version,
            source,
        ]
        return hashlib.sha256(json.dumps(spec, ensure_ascii=False).encode()).hexdigest()

    async def load(self, keys: list[str]) -> dict[str, dict[str, Any]]:
        if not keys:
            return {}
        rows = await self.db.execute(
            select(VideoIndexNode.cache_key, VideoIndexNode.payload).where(
                VideoIndexNode.media_id == self.media_id, VideoIndexNode.cache_key.in_(keys)
            )
        )
        return {key: payload for key, payload in rows}

    async def save(self, level: str, entries: dict[str, dict[str, Any]]) -> None:
        if not entries:
            return
        rows = [
            dict(
                media_id=self.media_id,
                cache_key=key,
                level=level,
                model=self.settings.llm_model,
                prompt_version=self.settings.index_prompt_version,
                payload=payload,
            )
            for key, payload in sorted(entries.items())
        ]
        await self.db.execute(insert(VideoIndexNode).values(rows).on_conflict_do_nothing())
        await self.db.commit()


def estimate_tokens(text: str) -> int:
    """Approximate input cost without requiring a provider-specific tokenizer."""
    ascii_chars = len(text.encode("ascii", "ignore"))
    return len(text) - ascii_chars + (ascii_chars + 2) // 3


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = (limit - 1) // 2
    return text[:half] + "…" + text[-half:]


def _pack(lines: Sequence[str], budget: int, fanout: int) -> list[str]:
    batches: list[str] = []
    current: list[str] = []
    used = 0
    for line in lines:
        cost = estimate_tokens(line) + 1
        if current and (used + cost > budget or len(current) >= fanout):
            batches.append("\n".join(current))
            current, used = [], 0
        current.append(line)
        used += cost
    if current:
        batches.append("\n".join(current))
    return batches


def _source_lines(group: list[VideoSegment], budget: int) -> list[str]:
    lines = []
    for seg in group:
        prefix = f"segment_start_ms={seg.start_ms} end_ms={seg.end_ms} "
        text = f"ASR: {seg.transcript or ''}\nOCR: {' | '.join(seg.ocr_texts or [])}"
        # Even a single dense slide can exceed the entire request budget.
        width = budget - len(prefix) - 1
        for start in range(0, len(text), width):
            lines.append(prefix + text[start : start + width])
    return lines


def _extractive(group: list[VideoSegment]) -> Summary:
    snippets = [
        _excerpt(" ".join([s.transcript or "", *(s.ocr_texts or [])]).strip(), 560 // len(group))
        for s in group
    ]
    text = " … ".join(snippets).strip() or "无可用文本"
    return Summary(title=text[:60], summary=text[:600])


class IndexBuilder:
    """Model calls run concurrently. Only the owning coroutine touches the DB session."""

    def __init__(
        self, db: AsyncSession, media_id: uuid.UUID, settings: Settings, model: IndexModel | None
    ):
        self.cache = IndexCache(db, media_id, settings)
        self.settings = settings
        self.model = model
        self.tokens = 0
        self.cache_hits = 0
        self.calls = 0
        self._deadline: float | None = None

    async def _generate(self, level: str, text: str) -> Summary:
        if self.model is None:
            raise RuntimeError("Missing summary provider")
        if self._deadline is None:
            self._deadline = asyncio.get_running_loop().time() + self.settings.index_timeout_seconds
        if asyncio.get_running_loop().time() >= self._deadline:
            raise TimeoutError
        self.calls += 1
        timeout = asyncio.timeout_at(self._deadline)
        try:
            async with timeout:
                summary, tokens = await self.model.summarize_index(level, text)
        except Exception as exc:
            if timeout.expired():
                # Coarse event-loop clocks can still report time just before the deadline.
                self._deadline = 0.0
            raise RuntimeError(f"Index provider failed ({type(exc).__name__})") from exc
        self.tokens += tokens
        return summary

    async def _window(
        self, group: list[VideoSegment], lines: list[str], generate: bool
    ) -> IndexNode:
        budget = self.settings.index_input_tokens
        starts = [s.start_ms for s in group]
        fallback = not (generate and self.settings.index_enabled and self.model)
        if not fallback:
            try:
                batches = _pack(lines, budget, self.settings.index_max_children)
                while len(batches) > 1:
                    # Compact partial results guarantee at least two fit in the next round.
                    parts = []
                    for batch in batches:
                        part = await self._generate("L2", batch)
                        refs = [
                            f.segment_start_ms
                            for f in part.key_facts
                            if f.segment_start_ms in starts
                        ]
                        parts.append(f"segment_start_ms={refs} {part.summary}")
                    batches = _pack(parts, budget, self.settings.index_max_children)
                result = await self._generate("L2", batches[0])
                result = result.model_copy(
                    update={
                        "key_facts": [f for f in result.key_facts if f.segment_start_ms in starts],
                    }
                )
            except (TimeoutError, RuntimeError) as exc:
                logger.warning("L2 window %s degraded (%s)", starts[0], type(exc).__name__)
                fallback = True
        if fallback:
            result = _extractive(group)
        start = starts[0] // CHUNK_WINDOW_MS * CHUNK_WINDOW_MS
        return IndexNode(
            **result.model_dump(exclude={"chapters"}),
            fallback=fallback,
            start_ms=start,
            chunk_starts=[start],
            end_ms=max(s.end_ms for s in group),
            segment_starts=starts,
        )

    async def local(
        self, segments: Sequence[VideoSegment], *, generate: bool = True
    ) -> list[IndexNode]:
        groups: dict[int, list[VideoSegment]] = {}
        for seg in sorted(segments, key=lambda s: s.start_ms):
            groups.setdefault(seg.start_ms // CHUNK_WINDOW_MS, []).append(seg)
        budget = self.settings.index_input_tokens
        windows = {}
        for group in groups.values():
            lines = _source_lines(group, budget)
            key = self.cache.key("L2", json.dumps(lines, ensure_ascii=False))
            windows[key] = (group, lines)
        cached = await self.cache.load(list(windows))
        nodes = {k: IndexNode.model_validate(v) for k, v in cached.items()}
        self.cache_hits += len(nodes)
        missing = [key for key in windows if key not in nodes]
        width = self.settings.index_concurrency
        for offset in range(0, len(missing), width):
            keys = missing[offset : offset + width]
            results = await asyncio.gather(*(self._window(*windows[key], generate) for key in keys))
            nodes.update(zip(keys, results, strict=True))
            for key in keys:
                nodes[key].cache_key = key
            await self.cache.save(
                "L2", {k: nodes[k].model_dump() for k in keys if not nodes[k].fallback}
            )
        return [nodes[k] for k in windows]

    async def _aggregate(self, children: list[IndexNode], final: bool) -> IndexNode:
        level = "L3" if final else "REDUCE"
        source = "\n".join(_descriptor(child) for child in children)
        key = self.cache.key(level, json.dumps([source, [c.cache_key for c in children]]))
        cached = await self.cache.load([key])
        if key in cached:
            self.cache_hits += 1
            return IndexNode.model_validate(cached[key])
        summary = await self._generate(level, source)
        # Accept only boundaries at the beginning of an actual input child.
        labels = {ch.start_ms: ch for ch in summary.chapters}
        parent = IndexNode(
            title=summary.title,
            summary=summary.summary,
            keywords=summary.keywords,
            chapters=[labels[c.start_ms] for c in children if c.start_ms in labels],
            cache_key=key,
            start_ms=children[0].start_ms,
            end_ms=children[-1].end_ms,
            chunk_starts=[s for c in children for s in c.chunk_starts],
            segment_starts=[s for c in children for s in c.segment_starts],
        )
        await self.cache.save(level, {key: parent.model_dump()})
        return parent

    async def build(self, segments: Sequence[VideoSegment], goal: str) -> VideoIndex:
        if not segments or not self.settings.index_enabled or not needs_overview(goal):
            return VideoIndex()
        budget = self.settings.index_input_tokens
        # Plan directly from L1 whenever the entire context fits the planner.
        raw = [f"{s.transcript or ''} {' | '.join(s.ocr_texts or [])}" for s in segments]
        if (
            sum(len(t) + 96 for t in raw) <= 8000
            and sum(estimate_tokens(t) + 40 for t in raw) <= budget
        ):
            return VideoIndex()

        windows = await self.local(segments)
        result = VideoIndex(
            level="L2",
            windows=windows,
            degraded=any(w.fallback for w in windows),
            chapters=_chapters(windows, {w.start_ms: w.title for w in windows}),
        )
        if (
            result.degraded
            or len(windows) == 1
            or (
                windows[-1].end_ms <= 30 * 60_000
                and sum(estimate_tokens(_descriptor(w)) + 1 for w in windows) <= budget
                and len(windows) <= self.settings.index_max_children
            )
        ):
            return result

        children = windows
        try:
            while True:
                groups = _pack(
                    [_descriptor(c) for c in children], budget, self.settings.index_max_children
                )
                if len(groups) == 1:
                    overview = await self._aggregate(children, final=True)
                    break
                # Each descriptor is one line and at most 680 chars, so every round shrinks.
                parents: list[IndexNode] = []
                offset = 0
                for group in groups:
                    count = group.count("\n") + 1
                    batch = children[offset : offset + count]
                    parents.append(
                        batch[0] if count == 1 else await self._aggregate(batch, final=False)
                    )
                    offset += count
                children = parents
                result.depth += 1
        except (TimeoutError, RuntimeError, ValueError, OSError) as exc:
            logger.warning("Outline unavailable, retaining L2 (%s)", type(exc).__name__)
            result.degraded = True
            return result

        labels = {ch.start_ms: ch.title for ch in overview.chapters}
        if not labels:
            labels = {c.start_ms: c.title for c in children}
        labels.setdefault(windows[0].start_ms, windows[0].title)
        result.chapters = _chapters(windows, labels)
        result.level = "L3"
        result.overview = overview
        result.depth += 1
        return result


def _descriptor(node: IndexNode) -> str:
    text = f"start_ms={node.start_ms} end_ms={node.end_ms} {node.title} | {node.summary} | "
    return _excerpt(" ".join((text + " ".join(node.keywords)).split()), 680)


def _chapters(windows: list[IndexNode], labels: dict[int, str]) -> list[Chapter]:
    chapters: list[Chapter] = []
    for window in windows:
        if window.start_ms in labels:
            chapters.append(
                Chapter(
                    title=labels[window.start_ms],
                    start_ms=window.segment_starts[0],
                    end_ms=window.end_ms,
                    chunk_starts=[],
                    segment_starts=[],
                )
            )
        chapters[-1].end_ms = window.end_ms
        chapters[-1].chunk_starts.append(window.start_ms)
        chapters[-1].segment_starts.extend(window.segment_starts)
    return chapters


def needs_overview(goal: str) -> bool:
    """Do not pay for a full index for timestamp lookups and narrow fact questions."""
    if re.search(
        r"全片|整个|全局|全文|全视频|跨章节|对比|比较|前后|首尾|throughout|compare", goal, re.I
    ):
        return True
    if re.search(
        r"\d+[:：分秒]|第.{1,5}章|哪[个里段]|多少|何时|怎么|如何|什么|[?？]|"
        r"\b(when|where|how|what|why)\b",
        goal,
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"总结|概要|归纳|概括|内容|梳理|整理|提炼|分析|提取|大纲|章节|笔记|要点|复习|"
            r"框架|纪要|评估|审查|创作|口播|脚本|summary|summari[sz]e|outline|overview|"
            r"highlights|review|analy[sz]e|notes|chapters|recap|script",
            goal,
            re.I,
        )
    )


def planning_context(index: VideoIndex) -> str | None:
    if not index.windows:
        return None
    lines = ["Navigation only. Do not cite these generated summaries as evidence."]
    if index.overview:
        lines.append(_descriptor(index.overview))
    for chapter in index.chapters:
        lines.append(f"[{chapter.start_ms}-{chapter.end_ms} ms] {chapter.title}")
    # Section headings come first, so the planner still sees late chapters on dense videos.
    lines.extend(_descriptor(node) for node in index.windows)
    return "\n".join(lines)[:8000]


def index_trace(index: VideoIndex, builder: IndexBuilder) -> dict[str, Any]:
    return {
        "level": index.level,
        "model": builder.settings.llm_model,
        "prompt_version": builder.settings.index_prompt_version,
        "model_calls": builder.calls,
        "estimated_tokens": builder.tokens,
        "cache_hits": builder.cache_hits,
        "window_count": len(index.windows),
        "depth": index.depth,
        "degraded": index.degraded,
        "overview": index.overview.summary if index.overview else None,
        "chapters": [c.model_dump() for c in index.chapters],
    }
