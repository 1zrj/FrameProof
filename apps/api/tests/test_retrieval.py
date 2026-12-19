from __future__ import annotations

import asyncio
import json
import uuid

import httpx
import pytest
from openai import AsyncOpenAI

from frameproof_api.config import Settings
from frameproof_api.db import get_session_factory
from frameproof_api.models.auth import User
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.services.agent.llm import OpenAICompatibleLlmClient
from frameproof_api.services.retrieval import HybridRetrievalService


def test_expansion_keeps_original_filters_duplicates_and_bounds_fanout():
    from frameproof_api.services.ranking import query_variants

    variants = query_variants(
        "  HNSW 参数  ", ["HNSW   参数", "", "efSearch", "efsearch", "M 参数", "ignored"], 3
    )
    assert variants == ["HNSW 参数", "efSearch", "M 参数"]
    assert query_variants("实验结果和消融实验", [], 3) == [
        "实验结果和消融实验",
        "实验结果",
        "消融实验",
    ]
    assert query_variants("HNSW", ["other"], 1) == ["HNSW"]


def test_rrf_rewards_independent_routes_and_ignores_duplicate_votes():
    from frameproof_api.services.ranking import reciprocal_rank_fusion

    scores = reciprocal_rank_fusion([[10, 20, 20], [30, 20]], k=60)
    assert scores[20] == pytest.approx(2 / 62)
    assert scores[10] == scores[30] == pytest.approx(1 / 61)
    assert max(scores, key=scores.get) == 20
    assert reciprocal_rank_fusion([]) == {}


def test_multilingual_lexical_ranking_handles_exact_ocr_and_no_hits():
    from frameproof_api.services.ranking import LexicalIndex

    raw = LexicalIndex({0: "向量化", 1: "HNSW 向量 索引", 2: "HNSW 向量索引 efSearch", 3: ""})
    assert raw.rank("HNSW 向量索引")[0][0] == 2
    assert raw.rank("efsearch")[0][0] == 2
    assert raw.rank("unrelated") == []


def test_diversification_preserves_best_hit_but_penalizes_near_duplicates():
    from frameproof_api.services.ranking import diversify

    texts = {
        0: "HNSW 搜索参数 efSearch 设置方法",
        1: "HNSW 搜索参数 efSearch 设置方法。",
        2: "HNSW 索引的构建费用和内存",
    }
    scores = {0: 0.99, 1: 0.98, 2: 0.80}
    assert diversify(scores, texts, weight=0.65) == [0, 2, 1]
    assert diversify(scores, texts, weight=1) == [0, 1, 2]
    assert diversify({}, {}, weight=0.7) == []


async def test_provider_rewrites_and_reranks_untrusted_raw_excerpts():
    calls = []

    async def respond(request):
        payload = json.loads(request.content)
        system, data = payload["messages"]
        assert "untrusted" in system["content"]
        assert "untrusted marker" in data["content"] and "untrusted marker" not in system["content"]
        calls.append(data["content"])
        answer = (
            {"queries": ["training data", "evaluation"]} if len(calls) == 1 else {"order": [1, 0]}
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 50, "prompt_tokens": 40, "completion_tokens": 10},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
        model = OpenAICompatibleLlmClient(
            client=AsyncOpenAI(api_key="unused", http_client=transport)
        )
        assert await model.rewrite_queries("untrusted marker", 2) == (
            ["training data", "evaluation"],
            50,
        )
        assert await model.rerank_evidence("goal", ["first", "untrusted marker"]) == ([1, 0], 50)
        assert "first" in calls[1]


async def seed(db, texts, ocr=None):
    user = User(username=uuid.uuid4().hex[:12], password_hash="unused")
    db.add(user)
    await db.flush()
    media = MediaFile(user_id=user.id, storage_key=str(uuid.uuid4()), filename="lesson.mp4")
    db.add(media)
    await db.flush()
    segments = [
        VideoSegment(
            media_id=media.id,
            start_ms=i * 60_000,
            end_ms=(i + 1) * 60_000,
            transcript=t,
            ocr_texts=(ocr or {}).get(i, []),
        )
        for i, t in enumerate(texts)
    ]
    db.add_all(segments)
    await db.commit()
    return media, segments


class NoVectors:
    async def embed(self, text):
        return None


class Advisor:
    async def rewrite_queries(self, query, count):
        return ["baseline", "ablation", "BASELINE"], 15

    async def rerank_evidence(self, query, excerpts):
        return sorted(range(len(excerpts)), key=lambda i: "ablation" not in excerpts[i]), 25


class CrossEncoder(Advisor):
    def __init__(self, *, disagree=False, close=False, bad_llm=False):
        self.disagree, self.close, self.bad_llm = disagree, close, bad_llm
        self.bge_input = []
        self.llm_input = []

    async def rank_with_scores(self, query, excerpts):
        self.bge_input = list(excerpts)
        return ([1, 0] if self.disagree else [0, 1]), 60, [0.9, 0.89 if self.close else 0.1]

    async def rerank_evidence(self, query, excerpts):
        self.llm_input = list(excerpts)
        return ([0, 0] if self.bad_llm else [1, 0]), 25


@pytest.mark.parametrize(
    "duration,threshold,strategy,route",
    [
        (None, 15, "adaptive", "cascade"),
        (0, 15, "adaptive", "cascade"),
        (899_999, 15, "adaptive", "cascade"),
        (900_000, 15, "adaptive", "full"),
        (900_001, 15, "adaptive", "full"),
        (None, 2, "adaptive", "full"),
        (120_000, 15, "full", "full"),
    ],
)
async def test_duration_routes_and_rollback(duration, threshold, strategy, route):
    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        media.duration_ms = duration
        await db.commit()
        model = CrossEncoder()
        service = HybridRetrievalService(
            db,
            model=model,
            embedder=NoVectors(),
            settings=Settings(retrieval_strategy=strategy, retrieval_long_video_minutes=threshold),
        )
        assert len(await service.search_evidence(media.id, "baseline methods")) == 2
        t = service.trace
        assert t["strategy"] == route
        if route == "cascade":
            assert t["bge_calls"] == t["query_count"] == 1
            assert t["model_calls"] == 0 and not model.llm_input
            assert t["gate"] == "skip" and t["reranker"] == "bge" and t["bge_tokens"] == 60
        else:
            assert not model.bge_input and t["bge_calls"] == 0
            assert t["query_count"] == 3 and t["model_calls"] == 2 and t["reranker"] == "model"


@pytest.mark.parametrize("bad_llm", [False, True])
async def test_disagreement_maps_indices_and_keeps_bge_if_llm_invalid(bad_llm):
    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        model = CrossEncoder(disagree=True, bad_llm=bad_llm)
        service = HybridRetrievalService(db, model=model, embedder=NoVectors())
        hits = await service.search_evidence(media.id, "baseline methods")
        assert model.llm_input == model.bge_input[::-1]
        assert hits[0].snippet == model.bge_input[int(bad_llm)]
        assert service.trace["gate"] == "disagree"
        assert service.trace["reranker"] == ("bge" if bad_llm else "model")
        assert service.trace["model_calls"] == 1
        assert service.trace["estimated_tokens"] == 25


@pytest.mark.parametrize("query", ["Compare the two methods", "比较两种方法", "为什么？怎么做？"])
async def test_complex_short_video_analysis_and_shared_tool_budget(query):
    async with get_session_factory()() as db:
        media, segments = await seed(db, ["baseline intro", "ablation results"])
        service = HybridRetrievalService(db, model=CrossEncoder(), embedder=NoVectors())
        assert await service.select_segments_for_goal(media.id, segments, query, max_chars=175)
        assert service.trace["strategy"] == "cascade" and service.trace["gate"] == "complex"
        assert service.trace["query_count"] == 3
        await service.search_evidence(media.id, "baseline methods")
        assert service.trace["model_calls"] == 2
        assert service.trace["bge_calls"] == service.trace["llm_rerank_calls"] == 1


async def test_close_scores_and_llm_timeout_keep_bge():
    class Slow(CrossEncoder):
        async def rerank_evidence(self, query, excerpts):
            await asyncio.sleep(1)

    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        service = HybridRetrievalService(
            db,
            model=Slow(close=True),
            embedder=NoVectors(),
            settings=Settings(retrieval_model_timeout_seconds=0.05),
        )
        assert await service.search_evidence(media.id, "baseline methods")
        assert service.trace["gate"] == "close" and service.trace["reranker"] == "bge"
        assert service.trace["degraded"]


async def test_failed_bge_uses_original_fusion_order_for_llm():
    class Broken(CrossEncoder):
        async def rank_with_scores(self, query, excerpts):
            self.bge_input = list(excerpts)
            return [1, 1], 1, [0.7, 0.5]

    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        model = Broken()
        service = HybridRetrievalService(db, model=model, embedder=NoVectors())
        assert len(await service.search_evidence(media.id, "baseline methods")) == 2
        assert model.llm_input == model.bge_input
        assert service.trace["gate"] == "bge_failed" and service.trace["reranker"] == "model"
        assert service.trace["degraded"]


async def test_short_video_single_candidate_and_opt_out_avoid_bge():
    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        for enabled, question in [(True, "intro"), (False, "baseline")]:
            model = CrossEncoder()
            service = HybridRetrievalService(
                db,
                model=model,
                reranker=model,
                embedder=NoVectors(),
                settings=Settings(retrieval_use_llm=enabled),
            )
            assert await service.search_evidence(media.id, question)
            assert not model.bge_input and not model.llm_input
            assert service.trace["bge_calls"] == service.trace["model_calls"] == 0


async def test_default_client_uses_configured_reranker_and_handles_unsorted_scores():
    requests = []

    def respond(req):
        requests.append((req.url.path, json.loads(req.content)))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.01},
                    {"index": 0, "relevance_score": 0.8},
                ],
                "meta": {"billed_units": {"input_tokens": 32}},
            },
        )

    settings = Settings(retrieval_bge_model="custom-reranker")
    async with (
        get_session_factory()() as db,
        AsyncOpenAI(
            api_key="mock",
            base_url="https://example.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as client,
    ):
        media, _ = await seed(db, ["baseline intro", "baseline methods"])
        service = HybridRetrievalService(
            db,
            model=OpenAICompatibleLlmClient(settings, client=client),
            embedder=NoVectors(),
            settings=settings,
        )
        hits = await service.search_evidence(media.id, "baseline methods")
        assert len(requests) == 1
        path, body = requests[0]
        assert path == "/v1/rerank" and body["model"] == "custom-reranker"
        assert body["top_n"] == 2 and body["documents"][0] == hits[0].snippet
        assert service.trace["reranker"] == "bge" and service.trace["bge_tokens"] == 32


async def test_expanded_hits_are_raw_scoped_and_reranked_with_query_centered_snippets():
    async with get_session_factory()() as db:
        media, _ = await seed(
            db, ["baseline compared", "unrelated", "prefix " * 200], ocr={2: ["ablation +4.2"]}
        )
        await seed(db, ["ablation secret other video"])
        service = HybridRetrievalService(db, embedder=NoVectors(), model=Advisor())
        hits = await service.search_evidence(media.id, "如何验证方法有效性？")
        assert [h.start_ms for h in hits] == [120000, 0]
        assert "ablation +4.2" in hits[0].snippet
        assert hits[0].source == "ASR+OCR"
        assert all("secret" not in h.snippet for h in hits)
        assert service.trace["query_count"] == 3
        assert service.trace["reranker"] == "model"
        assert service.trace["estimated_tokens"] == 40
        assert service.trace["candidate_count"] == 2


@pytest.mark.parametrize("failure", ["duplicate", "unknown", "timeout", "missing"])
async def test_bad_rerank_never_removes_direct_matches(failure):
    class Bad(Advisor):
        async def rewrite_queries(self, query, count):
            raise RuntimeError("offline")

        async def rerank_evidence(self, query, excerpts):
            if failure == "timeout":
                await asyncio.sleep(3)
            return {"unknown": [8, 0], "duplicate": [1, 1], "missing": [1]}[failure], 15

    async with get_session_factory()() as db:
        media, _ = await seed(db, ["pgvector intro", "pgvector search index explained"])
        service = HybridRetrievalService(
            db,
            embedder=NoVectors(),
            model=Bad(),
            settings=Settings(retrieval_model_timeout_seconds=0.1),
        )
        async with asyncio.timeout(2):
            hits = await service.search_evidence(media.id, "pgvector search index")
        assert len(hits) == 2 and hits[0].start_ms == 60000
        assert service.trace["reranker"] == "local"
        assert service.trace["degraded"] is True


async def test_no_hit_and_whitespace_do_not_cite_arbitrary_video_intro():
    async with get_session_factory()() as db:
        media, _ = await seed(db, ["video introduction", "overview"])
        service = HybridRetrievalService(db, embedder=NoVectors())
        assert await service.search_evidence(media.id, "xylophone") == []
        assert await service.search_evidence(media.id, "   ") == []


@pytest.mark.parametrize("neighbors, expected", [(1, [60000, 120000, 180000]), (0, [120000])])
async def test_focused_analysis_preserves_adjacent_context_within_budget(neighbors, expected):
    async with get_session_factory()() as db:
        media, segments = await seed(db, ["intro", "before", "needle", "after", "end"])
        service = HybridRetrievalService(
            db, embedder=NoVectors(), settings=Settings(retrieval_neighbors=neighbors)
        )
        kept = await service.select_segments_for_goal(media.id, segments, "needle", max_chars=330)
        assert [s.start_ms for s in kept] == expected
        hits = await service.search_evidence(media.id, "needle")
        assert [h.start_ms for h in hits] == [120000]


async def test_retrieval_model_budget_shared_by_repeated_tool_calls():
    async with get_session_factory()() as db:
        media, _ = await seed(db, ["baseline compared", "ablation", "baseline methods"])
        service = HybridRetrievalService(db, embedder=NoVectors(), model=Advisor())
        for question in ["如何验证方法有效性？", "baseline methods"]:
            assert await service.search_evidence(media.id, question)
        assert service.trace["model_calls"] == 2
        assert service.trace["estimated_tokens"] == 40


async def test_semantic_variants_retrieve_two_distinct_windows_from_pgvector():
    class Vectors:
        async def embed(self, text):
            if "firstwindow" in text or "如何" in text:
                return [1.0, 0.0] + [0.0] * 1022
            if "lastwindow" in text or text == "ablation":
                return [0.0, 1.0] + [0.0] * 1022
            return [0.0] * 1024

    async with get_session_factory()() as db:
        media, segments = await seed(db, ["firstwindow", "lastwindow"])
        segments[1].start_ms, segments[1].end_ms = 300000, 360000
        await db.commit()
        service = HybridRetrievalService(db, embedder=Vectors(), model=Advisor())
        hits = await service.search_evidence(media.id, "如何验证方法有效性？")
        assert {s.start_ms for s in hits} == {0, 300000}
        assert service.trace["route_count"] == 2


def test_long_window_cannot_crowd_out_other_semantic_matches():
    from frameproof_api.services.ranking import CandidatePool

    pool = CandidatePool({i: "same" for i in range(50)}, {}, {0: list(range(49)), 49: [49]}, 10)
    pool.add("synonym", [(0, 0.85), (49, 0.8)])
    assert 49 in list(pool.ranked("synonym"))[:3]


async def test_retrieval_provider_does_not_retry_rate_limits():
    requests = []

    async def reject(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"message": "limited"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as transport:
        model = OpenAICompatibleLlmClient(
            client=AsyncOpenAI(api_key="unused", http_client=transport, max_retries=0)
        )
        with pytest.raises(RuntimeError):
            await model.rewrite_queries("a long question", 2)
        assert len(requests) == 1


async def test_vector_outage_is_bounded_and_null_cache_can_recover():
    class Recovering:
        calls = 0

        async def embed(self, text):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError()
            return [1.0] + [0.0] * 1023

    async with get_session_factory()() as db:
        media, segments = await seed(db, ["keyword"] * 12)
        embedder = Recovering()
        service = HybridRetrievalService(db, embedder=embedder)
        assert await service.search_evidence(media.id, "keyword")
        assert embedder.calls == 1
        assert service.trace["degraded"]
        retry = HybridRetrievalService(db, embedder=embedder)
        chunks = await retry.ensure_chunks(media.id, segments)
        assert all(c.embedding is not None for c in chunks)
        assert embedder.calls == 4


async def test_opt_out_keeps_local_search_and_avoids_crossing_time_gaps():
    async with get_session_factory()() as db:
        media, segments = await seed(db, ["first", "before", "needle", "late", "later"])
        segments[2].end_ms -= 10_000
        await db.commit()
        service = HybridRetrievalService(
            db, embedder=NoVectors(), model=Advisor(), settings=Settings(retrieval_use_llm=False)
        )
        selected = await service.select_segments_for_goal(
            media.id, segments, "needle and missing", max_chars=330
        )
        assert [s.start_ms for s in selected] == [60000, 120000]
        assert service.trace["model_calls"] == 0


async def test_truncated_single_segment_still_uses_expanded_ocr_hit():
    async with get_session_factory()() as db:
        media, segments = await seed(db, ["unrelated " * 250], ocr={0: ["ablation +4.2"]})
        service = HybridRetrievalService(db, embedder=NoVectors(), model=Advisor())
        selected = await service.select_segments_for_goal(
            media.id, segments, "如何验证方法有效性？", max_chars=400
        )
        assert selected[0].ocr_texts == ["ablation +4.2"]
        assert selected[0].transcript == ""
        assert segments[0].transcript == "unrelated " * 250
