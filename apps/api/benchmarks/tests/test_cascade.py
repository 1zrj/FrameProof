"""Offline regression tests for conditional LLM reranking."""

from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.reports.ablation import stage_checks
from benchmarks.reports.cascade import gate_summary
from benchmarks.runners.dynamic import RERANKER, Cascade, gate, parse_ranking


@pytest.mark.parametrize(
    "query,idx,p,q,reason",
    [
        ("Compare A and B", 0, 0.99, 0.1, "complex"),
        ("A?", 1, 0.99, 0.1, "disagree"),
        ("A?", 0, 0.7, 0.5, "close"),
        ("A?", 0, 0.75, 0.5, "close"),
        ("A?", 0, 0.8, 0.5, "skip"),
        ("A?", 0, 0.0, 0.0, "close"),
        ("A?", 0, 1.0, 1.0, "close"),
    ],
)
def test_fixed_gate(query, idx, p, q, reason):
    assert gate(query, idx, p, q) == reason


@pytest.mark.parametrize("score", [1.1, -0.1, float("nan")])
def test_score_must_be_bounded(score):
    with pytest.raises(ValueError):
        parse_ranking({"results": [{"index": 0, "relevance_score": score}]}, 1)


async def test_llm_sees_bge_order_and_maps_back_to_original_candidates():
    calls = Mock(rerank_evidence=AsyncMock(return_value=([1, 2, 0], 80)))
    service = Cascade(calls, None)
    service.rank_with_scores = AsyncMock(return_value=([2, 0, 1], 30, [0.9, 0.2, 0.1]))
    result = await service.rerank_evidence("Q", ["alpha", "beta", "gamma"])
    calls.rerank_evidence.assert_awaited_once_with("Q", ["gamma", "alpha", "beta"])
    assert result == ([0, 1, 2], 110)
    assert service.decision["llm_applied"]


async def test_no_llm_for_clear_first_place():
    calls = Mock(rerank_evidence=AsyncMock())
    service = Cascade(calls, None)
    service.rank_with_scores = AsyncMock(return_value=([0, 2, 1], 30, [0.9, 0.2, 0.1]))
    assert await service.rerank_evidence("Q", ["a", "b", "c"]) == ([0, 2, 1], 30)
    calls.rerank_evidence.assert_not_awaited()
    assert not service.decision["llm_requested"]


async def test_failed_refinement_keeps_bge_order_and_records_failure():
    calls = Mock(rerank_evidence=AsyncMock(side_effect=RuntimeError("unavailable")))
    service = Cascade(calls, None)
    service.rank_with_scores = AsyncMock(return_value=([1, 0], 30, [0.6, 0.5]))
    assert await service.rerank_evidence("Q", ["a", "b"]) == ([1, 0], 30)
    assert service.decision["llm_requested"] and not service.decision["llm_applied"]


def test_report_detects_unexpected_llm_skip_and_changed_hits():
    decision = dict(
        reason="skip", first_index=0, top_scores=[0.95, 0.1], llm_requested=False, llm_applied=False
    )
    trace = dict(
        multi_enabled=False,
        degraded=False,
        dense_queries=1,
        query_count=1,
        dense_hits=1,
        candidate_count=2,
        rewrite_count=0,
        reranker="model",
        stage_ms={"bge": 30},
        gate=decision,
        rerank_model=RERANKER,
        usage={},
    )
    row = dict(
        method="cascade",
        question="q",
        trace=trace,
        answerable=False,
        hits=[],
        case_id="case",
        video_id="video",
    )
    assert stage_checks(row)
    decision["top_scores"] = [0.95, 0.94]
    assert not stage_checks(row)
    with pytest.raises(ValueError, match="ranking changed"):
        gate_summary([row, dict(row, method="dynamic", hits=[1])])
