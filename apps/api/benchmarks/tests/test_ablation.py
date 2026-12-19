"""Offline unit checks for the paid suite. No Docker or live API is needed."""

import json
from collections import Counter

import pytest

from benchmarks.datasets.source import ROOT
from benchmarks.reports.ablation import cost, paired, stage_checks
from benchmarks.runners.ablation import ACTIVE, PLAN, Calls, Variant
from frameproof_api.config import Settings
from frameproof_api.services.ranking import diversify


def test_plan_includes_pilot_and_150_distinct_dev_cases():
    spec = json.loads(PLAN.read_bytes())
    pilot = json.loads((ROOT / "pilot.json").read_bytes())
    for key, n in (("tutorialvqa", 100), ("lecturebench", 50)):
        ids = spec[key]["case_ids"]
        assert len(ids) == len(set(ids)) == n
        assert all(":dev:" in i for i in ids)
        assert set(pilot[key]["case_ids"]) <= set(ids)


def test_cost_discount_and_free_embedding():
    assert cost({"embedding_tokens": 1000000}) == 0
    assert cost(
        dict(input_tokens=1000000, cached_tokens=500000, output_tokens=1000000)
    ) == pytest.approx(8.2)


def test_relevance_only_tie_break():
    assert diversify({30: 0.2, 10: 0.2, 20: 0.9}, {}, weight=1) == [20, 10, 30]


def test_variant_flags_are_independent():
    settings = Settings.model_construct(llm_api_key="", retrieval_use_llm=True)
    for method in ("no_multi", "no_mmr", "no_vector", "no_rerank", "full"):
        variant = Variant(None, settings, object(), method, None)
        assert (variant.settings.retrieval_query_limit == 1) == (method == "no_multi")
        assert (variant.settings.retrieval_mmr_weight == 1) == (method == "no_mmr")
        assert variant.model is not None
    assert settings.retrieval_query_limit == 3


async def test_matching_rerank_inputs_only_and_standalone_cost():
    calls = Calls(Settings.model_construct(), object())

    async def rerank(q, texts):
        ACTIVE.get()["input_tokens"] += 15
        return [1, 0], 15

    calls.model.rerank_evidence = rerank
    await calls.rerank_evidence("q", ["a", "b"])
    assert calls.measurements()["restored_ms"] == 0
    calls.start_method()
    await calls.rerank_evidence("q", ["a", "b"])
    assert len(calls.events) == 1 and calls.measurements()["usage"]["input_tokens"] == 15
    assert calls.measurements()["restored_ms"] == calls.events[0]["ms"]
    calls.start_method()
    await calls.rerank_evidence("q", ["b", "a"])
    assert len(calls.events) == 2 and calls.measurements()["restored_ms"] == 0


def test_parallel_vector_latency_uses_max():
    calls = Calls(Settings.model_construct(), object())
    calls.events = [
        dict(stage=stage, ms=ms, usage=Counter(requests=1))
        for stage, ms in [("vector", 20), ("vector", 30), ("rerank", 100)]
    ]
    calls.used = [(0, True), (1, True), (2, True)]
    assert calls.measurements()["restored_ms"] == 130
    assert calls.measurements()["usage"]["requests"] == 3


def test_stage_checks_reject_unexpected_fallback():
    trace = dict(
        degraded=False,
        query_count=3,
        dense_queries=0,
        dense_hits=0,
        candidate_count=5,
        rewrite_count=2,
        reranker="model",
    )
    assert stage_checks(dict(method="no_vector", trace=trace))
    assert not stage_checks(dict(method="full", trace=trace))
    trace.update(dense_queries=3, dense_hits=5, reranker="local")
    assert stage_checks(dict(method="no_rerank", trace=trace))
    assert not stage_checks(dict(method="no_vector", trace=trace))
    trace.update(degraded=True)
    assert not stage_checks(dict(method="no_rerank", trace=trace))


def test_paired_effect_ignores_unanswerable_and_rejects_misalignment():
    def item(i, score):
        return dict(
            case_id=str(i),
            answerable=i != 3,
            video_id=i,
            thresholds={"0.5": {"metrics": {"recall@5": score}}},
        )

    full = [item(1, 1), item(2, 0.5), item(3, 0)]
    other = [item(1, 0), item(2, 1), item(3, 1)]
    result = paired(full, other, "0.5", "recall@5")
    assert result["delta"] == 0.25 and result["wins"] == result["losses"] == 1
    assert result["video_bootstrap_95"] == [-0.5, 1.0]
    with pytest.raises(ValueError, match="misaligned"):
        paired(full, other[::-1], "0.5", "recall@5")
