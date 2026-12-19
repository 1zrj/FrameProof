from __future__ import annotations

import asyncio
import uuid

from sqlalchemy import delete, select

from frameproof_api.config import Settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.auth import User
from frameproof_api.models.media import MediaFile, VideoSegment


async def seed(db, count=12, *, size=100):
    user = User(username=uuid.uuid4().hex[:12], password_hash="unused")
    db.add(user)
    await db.flush()
    media = MediaFile(user_id=user.id, storage_key=str(uuid.uuid4()), filename="lecture.mp4")
    db.add(media)
    await db.flush()
    segments = [
        VideoSegment(
            media_id=media.id,
            start_ms=i * 60_000,
            end_ms=(i + 1) * 60_000,
            transcript=f"RAW_{i} " + "知识" * size,
            ocr_texts=[f"slide-{i}"],
        )
        for i in range(count)
    ]
    db.add_all(segments)
    await db.commit()
    return media, segments


async def test_versioned_index_cache_is_media_scoped_and_cascades():
    from frameproof_api.services.video_index import IndexCache

    async with get_session_factory()() as db:
        media, _ = await seed(db)
        other, _ = await seed(db)
        cache = IndexCache(db, media.id, Settings(llm_model="m1", index_prompt_version="v1"))
        key = cache.key("L2", "source")
        assert key != cache.key("L2", "edited source")
        assert key != cache.key("L3", "source")
        await cache.save("L2", {key: {"summary": "first"}})
        await cache.save("L2", {key: {"summary": "duplicate"}})
        assert (await cache.load([key]))[key]["summary"] == "first"
        assert await IndexCache(db, other.id, cache.settings).load([key]) == {}
        for changes in ({"llm_model": "m2"}, {"index_prompt_version": "v2"}):
            different = IndexCache(db, media.id, cache.settings.model_copy(update=changes))
            assert different.key("L2", "source") != key
        await db.execute(delete(MediaFile).where(MediaFile.id == media.id))
        await db.commit()
        assert await cache.load([key]) == {}


class Recorder:
    def __init__(self):
        self.calls = []
        self.active = self.peak = 0
        self.fail = False

    async def summarize_index(self, level, source):
        from frameproof_api.schemas.video_index import Summary

        self.calls.append((level, source))
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        if self.fail:
            raise TimeoutError("model unavailable")
        if level == "L2":
            return Summary(
                title="局部主题",
                summary="包含结尾"
                if ("tail-marker" in source or "包含结尾" in source)
                else "局部信息",
                keywords=["向量"],
                key_facts=[
                    {"text": "来自第一段", "segment_start_ms": 0},
                    {"text": "越界", "segment_start_ms": 9999999},
                ],
            ), 25
        return Summary(title="视频主题", summary="全局索引", keywords=["概念"]), 30


async def test_semantic_chunks_are_complete_bounded_cached_and_traceable():
    from frameproof_api.services.video_index import IndexBuilder

    settings = Settings(index_concurrency=2, index_input_tokens=1536)
    model = Recorder()
    async with get_session_factory()() as db:
        media, segments = await seed(db)
        segments[4].ocr_texts = ["tail-marker"]
        segments[6].transcript = "超长" * 2500 + "tail-marker"
        await db.commit()
        builder = IndexBuilder(db, media.id, settings, model)
        local = await builder.local(segments)
        assert [n.start_ms for n in local] == [0, 300000, 600000]
        assert local[0].summary == local[1].summary == "包含结尾"
        assert [f.segment_start_ms for f in local[0].key_facts] == [0]
        assert not local[1].key_facts
        assert local[2].segment_starts == [600000, 660000]
        assert model.peak == 2
        assert all(len(text) <= 1536 * 4 for _, text in model.calls)
        assert builder.tokens == len(model.calls) * 25
        model.calls.clear()
        again = IndexBuilder(db, media.id, settings, model)
        assert await again.local(segments) == local
        assert model.calls == []
        assert again.cache_hits == 3
        segments[11].transcript = "修订的原文"
        await db.commit()
        await again.local(segments)
        assert len(model.calls) == 1
        assert "修订的原文" in model.calls[0][1]


async def test_failed_chunk_keeps_tail_and_is_retried():
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, 5)
        segments[-1].ocr_texts = ["tail-marker"]
        await db.commit()
        model = Recorder()
        model.fail = True
        builder = IndexBuilder(db, media.id, Settings(), model)
        local = await builder.local(segments)
        assert local[0].fallback and "tail-marker" in local[0].summary
        model.fail = False
        local = await builder.local(segments)
        assert not local[0].fallback and local[0].summary == "包含结尾"
        assert len(model.calls) == 2


async def test_index_model_uses_structured_json_and_untrusted_data():
    import json

    import httpx
    from openai import AsyncOpenAI

    from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient

    async def respond(request):
        body = json.loads(request.content)
        system, source = body["messages"]
        assert "untrusted" in system["content"].lower()
        assert "segment_start_ms" in system["content"]
        assert "RAW_1" in source["content"] and "RAW_1" not in system["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"title": "主题", "summary": "总结", "keywords": ["术语"]}
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 115, "prompt_tokens": 100, "completion_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
        client = AsyncOpenAI(api_key="unused", http_client=transport)
        result, tokens = await OpenAICompatibleLlmClient(client=client).summarize_index(
            "L2", "RAW_1"
        )
        assert result.summary == "总结" and tokens == 115


async def test_recursive_index_is_bounded_and_resolves_all_l1_sources():
    from frameproof_api.services.video_index import IndexBuilder, estimate_tokens

    model = Recorder()
    settings = Settings(index_input_tokens=1536, index_max_children=3)
    async with get_session_factory()() as db:
        media, segments = await seed(db, 61)
        builder = IndexBuilder(db, media.id, settings, model)
        result = await builder.build(segments, "总结整个视频")
        assert result.level == "L3"
        assert result.overview.summary == "全局索引"
        assert result.depth >= 2
        assert len(result.windows) == 13
        assert [start for ch in result.chapters for start in ch.chunk_starts] == [
            node.start_ms for node in result.windows
        ]
        assert [start for ch in result.chapters for start in ch.segment_starts] == [
            seg.start_ms for seg in segments
        ]
        assert result.chapters[-1].end_ms == segments[-1].end_ms
        assert {level for level, _ in model.calls} == {"L2", "REDUCE", "L3"}
        for level, text in model.calls:
            assert estimate_tokens(text) <= 1536
            if level != "L2":
                assert "RAW_" not in text and "slide-" not in text
                assert len(text.splitlines()) <= 3
        model.calls.clear()
        replay = await IndexBuilder(db, media.id, settings, model).build(segments, "梳理课程大纲")
        assert replay.overview == result.overview
        assert not model.calls


async def test_adaptive_depth_and_failed_reduction():
    from frameproof_api.services.video_index import IndexBuilder

    class BrokenReduce(Recorder):
        async def summarize_index(self, level, source):
            if level != "L2":
                raise TimeoutError
            return await super().summarize_index(level, source)

    async with get_session_factory()() as db:
        media, segments = await seed(db, 35, size=180)
        model = BrokenReduce()
        builder = IndexBuilder(db, media.id, Settings(index_input_tokens=3000), model)
        assert (await builder.build(segments[:4], "总结全文")).level == "L1"
        assert (await builder.build(segments, "第31分钟讲了什么？")).level == "L1"
        assert not model.calls
        assert (await builder.build(segments[:14], "整理学习笔记")).level == "L2"
        result = await builder.build(segments, "总结整个视频")
        assert result.level == "L2" and result.degraded and result.overview is None
        assert len(result.windows) == 7
        assert result.chapters[-1].segment_starts[-1] == segments[-1].start_ms


async def test_model_boundaries_use_only_valid_chronological_chunks():
    from frameproof_api.schemas.video_index import Summary
    from frameproof_api.services.video_index import IndexBuilder

    class Chapters(Recorder):
        async def summarize_index(self, level, source):
            if level == "L3":
                return Summary(
                    title="章节",
                    summary="总览",
                    chapters=[
                        {"title": "第一部分", "start_ms": 0},
                        {"title": "虚构时间", "start_ms": 11111},
                        {"title": "第二部分", "start_ms": 900000},
                    ],
                ), 20
            return await super().summarize_index(level, source)

    async with get_session_factory()() as db:
        media, segments = await seed(db, 35, size=180)
        result = await IndexBuilder(db, media.id, Settings(), Chapters()).build(
            segments, "总结全文"
        )
        assert [c.title for c in result.chapters] == ["第一部分", "第二部分"]
        assert result.chapters[0].end_ms == 900000
        assert result.chapters[1].chunk_starts == [900000, 1200000, 1500000, 1800000]


class OfflineEmbeddings:
    async def embed(self, text):
        return None


async def test_retrieval_keeps_direct_raw_hits_and_balances_chapter_coverage():
    from frameproof_api.models.rag import VideoChunk
    from frameproof_api.services.retrieval import HybridRetrievalService
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, 40, size=160)
        segments[-1].transcript += " xylophone"
        await db.commit()
        retrieval = HybridRetrievalService(db, embedder=OfflineEmbeddings())
        await retrieval.search_evidence(media.id, "xylophone")
        index = await IndexBuilder(db, media.id, Settings(), Recorder()).build(segments, "总结视频")
        selected = await retrieval.select_segments_for_goal(
            media.id, segments, "总结视频", index=index, max_chars=1400
        )
        assert 2 <= len(selected) <= 3
        assert selected[0].start_ms < 300000 and selected[-1].start_ms >= 2100000
        chunks = (await db.scalars(select(VideoChunk))).all()
        assert len(chunks) == 8
        assert all("局部信息" in c.summary for c in chunks)
        hits = await retrieval.search_evidence(media.id, "xylophone", limit=1)
        assert hits[0].start_ms == segments[-1].start_ms
        assert "xylophone" in hits[0].snippet
        assert "局部信息" not in hits[0].snippet


async def test_worker_exposes_navigation_only_to_planner_and_verifies_against_l1():
    from frameproof_api.models.analysis import AnalysisJob
    from frameproof_api.schemas.analysis import (
        AgentPlan,
        AnalysisResultPayload,
        ConclusionItem,
        CriticFeedback,
        EvidenceItem,
    )
    from frameproof_api.services.agent import LlmCallResult
    from frameproof_api.services.jobs import AnalysisWorker

    contexts = {}

    class Agent(Recorder):
        async def plan_analysis(self, **kwargs):
            contexts["planner"] = kwargs["context_text"]
            return AgentPlan(tasks=["总结要点"]), 10

        async def generate_analysis(self, **kwargs):
            contexts["executor"] = kwargs["context_text"]
            return LlmCallResult(
                payload=AnalysisResultPayload(
                    title="test",
                    conclusions=[ConclusionItem(claim="全局索引", evidence_indexes=[0])],
                    evidence=[EvidenceItem(quote="全局索引", timestamp_ms=0, source="ASR")],
                ),
                model="test",
                duration_ms=10,
                estimated_tokens=20,
            )

        async def critique_analysis(self, **kwargs):
            contexts["critic"] = kwargs["context_text"]
            return CriticFeedback.model_validate(
                {
                    "passed": True,
                    "task_reviews": [{"task_index": 0, "status": "partial", "claim_indexes": [0]}],
                }
            ), 10

    async with get_session_factory()() as db:
        media, _ = await seed(db, 40, size=400)
        job = AnalysisJob(
            media_id=media.id,
            user_id=media.user_id,
            goal="总结整个视频",
            goal_digest="test",
            sequence=1,
        )
        db.add(job)
        await db.commit()
        agent = Agent()
        worker = AnalysisWorker(
            llm_client=agent, embedder=OfflineEmbeddings(), settings=Settings(agent_max_rounds=1)
        )
        assert await worker.run_once()
        await db.refresh(job)
        assert "全局索引" in contexts["planner"]
        assert "RAW_" in contexts["executor"] and "slide-39" in contexts["executor"]
        for role in ("executor", "critic"):
            assert "全局索引" not in contexts[role] and "局部信息" not in contexts[role]
        assert job.status == "completed_with_warnings"
        assert job.evaluation_json["invalid_evidence_indexes"] == [0]
        from frameproof_api.services.events import build_task_event

        quality = build_task_event(job).trace["quality"]
        assert quality["task_completion_rate"] == 0
        assert quality["tasks"][0]["status"] == "partial"
        assert quality["tasks"][0]["claim_indexes"] == [0]
        assert not quality["evidence"][0]["matched"]
        trace = job.trace_json["video_index"]
        assert job.trace_json["retrieval"]["query_count"] >= 1
        assert trace["level"] == "L3" and trace["model_calls"] == len(agent.calls)
        assert trace["chapters"][-1]["end_ms"] == 2400000
        assert trace["estimated_tokens"] == 8 * 25 + 30


async def test_single_window_local_lookup_still_finds_late_evidence():
    from frameproof_api.services.retrieval import HybridRetrievalService

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=5, size=800)
        segments[-1].ocr_texts = ["唯一实验结果"]
        await db.commit()
        retrieval = HybridRetrievalService(db, embedder=OfflineEmbeddings())
        kept = await retrieval.select_segments_for_goal(
            media.id,
            segments,
            "唯一实验结果",
            max_chars=2000,
        )
        assert [s.start_ms for s in kept] == [240000]


async def test_precise_lookup_and_disabled_index_skip_model_and_cache_generation():
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=40, size=300)
        model = Recorder()
        for settings, query in [
            (Settings(index_enabled=False), "总结视频"),
            (Settings(), "HNSW 参数"),
            (Settings(), "定位反向传播的定义"),
        ]:
            result = await IndexBuilder(db, media.id, settings, model).build(segments, query)
            assert result.level == "L1" and model.calls == []


async def test_degraded_model_deadline_does_not_poison_later_retry():
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=36, size=130)
        slow = Recorder()
        timed_out = await IndexBuilder(
            db, media.id, Settings(index_timeout_seconds=0.001), slow
        ).build(segments, "总结视频")
        assert timed_out.degraded and timed_out.overview is None
        assert len(slow.calls) <= 3
        healthy = Recorder()
        retry = await IndexBuilder(db, media.id, Settings(), healthy).build(segments, "总结视频")
        assert retry.level == "L3" and not retry.degraded


async def test_dense_segment_cannot_swallow_other_chapters_or_hide_direct_matches():
    from frameproof_api.services.agent.llm import format_segments_for_prompt
    from frameproof_api.services.retrieval import HybridRetrievalService
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=15, size=80)
        segments[0].transcript = "开头" * 14000 + "specificterm"
        await db.commit()
        retrieval = HybridRetrievalService(db, embedder=OfflineEmbeddings())
        result = await retrieval.select_segments_for_goal(
            media.id, segments, "specificterm", max_chars=1800
        )
        raw = format_segments_for_prompt(result)
        assert len(raw) <= 1800 and "specificterm" in raw
        assert result[0].transcript in segments[0].transcript
        assert len(segments[0].transcript) > 28000
        index = await IndexBuilder(db, media.id, Settings(), Recorder()).build(segments, "总结全文")
        selected = await retrieval.select_segments_for_goal(
            media.id, segments, "总结全文", index=index, max_chars=1800
        )
        assert {s.start_ms // 300000 for s in selected} == {0, 1, 2}


async def test_ten_hour_outline_reuses_recursive_nodes_and_preserves_last_window():
    from frameproof_api.services.video_index import IndexBuilder

    class FastRecorder(Recorder):
        async def summarize_index(self, level, source):
            from frameproof_api.schemas.video_index import Summary

            self.calls.append(level)
            return Summary(title="主题", summary="只供导航"), 5

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=600, size=45)
        model = FastRecorder()
        first = await IndexBuilder(db, media.id, Settings(), model).build(segments, "全视频大纲")
        assert model.calls.count("L2") == 120
        assert model.calls.count("L3") == 1
        assert first.level == "L3" and first.depth >= 2
        assert first.overview.segment_starts == [s.start_ms for s in segments]
        assert first.chapters[-1].end_ms == 36000000
        model.calls.clear()
        await IndexBuilder(db, media.id, Settings(), model).build(segments, "总结整个视频")
        assert not model.calls


async def test_tight_budget_covers_distinct_chapters_and_uses_fact_anchors():
    from frameproof_api.schemas.video_index import KeyFact
    from frameproof_api.services.retrieval import HybridRetrievalService
    from frameproof_api.services.video_index import IndexBuilder

    async with get_session_factory()() as db:
        media, segments = await seed(db, count=15, size=180)
        settings = Settings(index_input_tokens=4000)
        retrieval = HybridRetrievalService(db, embedder=OfflineEmbeddings(), settings=settings)
        index = await IndexBuilder(db, media.id, settings, Recorder()).build(segments, "总结视频")
        index.windows[1].key_facts = [KeyFact(text="中间关键事实", segment_start_ms=420000)]
        selected = await retrieval.select_segments_for_goal(
            media.id,
            segments,
            "总结视频",
            index=index,
            max_chars=1500,
        )
        assert [s.start_ms for s in selected] == [0, 420000, 840000]
