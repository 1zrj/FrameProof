"""Dynamic routing and dedicated reranking use no labels or live provider in these tests."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from benchmarks.reports.ablation import cost, stage_checks
from benchmarks.runners.ablation import Calls, Variant, account
from benchmarks.runners.dynamic import RERANKER, Dedicated, needs_multi, parse_ranking
from frameproof_api.config import Settings


@pytest.mark.parametrize(
    "query,expected",
    [
        ("How can I save a PDF?", False),
        ("word " * 24, False),
        ("word " * 25, True),
        ("Compare these layers", True),
        ("What is a layer AND how is it used?", True),
        ("Why? When?", True),
        ("Paint with red and blue", False),
    ],
)
def test_routing_and_query_budget(query, expected):
    assert needs_multi(query) is expected
    settings = Settings.model_construct(retrieval_use_llm=True)
    dedicated = object()
    for method in ("bge", "dynamic"):
        service = Variant(None, settings, object(), method, None, dedicated=dedicated, query=query)
        assert service.model is dedicated
        assert service.settings.retrieval_query_limit == (3 if expected or method == "bge" else 1)
    assert settings.retrieval_query_limit == 3


@pytest.mark.parametrize("bad", [[], [0], [0, 0], [0, 2], [False, 1], [-1, 0]])
def test_incomplete_or_malformed_results(bad):
    with pytest.raises(ValueError):
        parse_ranking({"results": [{"index": i, "relevance_score": 0.5} for i in bad]}, 2)


async def test_bge_response_order_billing_and_reuse():
    def request(req):
        body = json.loads(req.content)
        assert req.url.path == "/v1/rerank"
        assert body == dict(
            model=RERANKER, query="q", documents=["a", "b"], top_n=2, return_documents=False
        )
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.1},
                    {"index": 1, "relevance_score": 0.9},
                ],
                "meta": {"billed_units": {"input_tokens": 26}},
            },
        )

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(request), event_hooks={"response": [account]}
    )
    async with AsyncOpenAI(
        api_key="offline", base_url="https://example.invalid/v1", http_client=http
    ) as client:
        calls = Calls(Settings.model_construct(), client)
        dedicated = Dedicated(calls, client)
        for _ in range(2):
            calls.start_method()
            assert await dedicated.rerank_evidence("q", ["a", "b"]) == ([1, 0], 26)
            usage = calls.measurements()["usage"]
            assert usage == {"requests": 1, "rerank_tokens": 26}
            assert cost(usage) == 0
        assert len(calls.events) == 1 and calls.events[0]["stage"] == "bge"


def test_expected_single_query_and_local_when_one_candidate():
    t = dict(
        multi_enabled=False,
        degraded=False,
        dense_queries=1,
        query_count=1,
        dense_hits=1,
        rewrite_count=0,
        candidate_count=1,
        rerank_model=None,
        reranker="local",
    )
    row = dict(method="dynamic", question="How do I save?", trace=t)
    assert stage_checks(row)
    t["candidate_count"] = 2
    assert not stage_checks(row)
    t.update(reranker="model", rerank_model=RERANKER)
    assert stage_checks(row)
    row["question"] = "Compare the output formats"
    assert not stage_checks(row)
