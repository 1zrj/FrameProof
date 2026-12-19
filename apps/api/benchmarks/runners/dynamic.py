"""Paired benchmark adapters sharing the production routing rules and provider protocol."""

from frameproof_api.services.reranking import COMPOUND as COMPOUND
from frameproof_api.services.reranking import MIN_WORDS as MIN_WORDS
from frameproof_api.services.reranking import ODDS_RATIO as ODDS_RATIO
from frameproof_api.services.reranking import RERANKER as RERANKER
from frameproof_api.services.reranking import (
    gate,
    request_ranking,
)
from frameproof_api.services.reranking import needs_multi as needs_multi
from frameproof_api.services.reranking import parse_ranking as parse_ranking
from frameproof_api.services.reranking import rerank_tokens as rerank_tokens

METHODS = ("full", "bge", "dynamic")
CASCADE = ("full", "dynamic", "cascade")


class Dedicated:
    def __init__(self, calls, client):
        self.calls = calls
        self.client = client
        self.rewrite_queries = calls.rewrite_queries

    async def _request(self, query, excerpts):
        return await request_ranking(self.client, query, excerpts)

    async def rank_with_scores(self, query, excerpts):
        return await self.calls.invoke(
            "bge", (query, tuple(excerpts)), self._request, lambda value: bool(value[0])
        )

    async def rerank_evidence(self, query, excerpts):
        order, tokens, _ = await self.rank_with_scores(query, excerpts)
        return order, tokens


class Cascade(Dedicated):
    """Run LLM verification only when the current question and ranking warrant it."""

    def __init__(self, calls, client):
        super().__init__(calls, client)
        self.decision = {"reason": "too_few", "llm_requested": False, "llm_applied": False}

    async def rerank_evidence(self, query, excerpts):
        self.decision["reason"] = "bge_failed"
        order, tokens, scores = await self.rank_with_scores(query, excerpts)
        reason = gate(query, order[0], scores[0], scores[1])
        self.decision.update(reason=reason, first_index=order[0], top_scores=scores[:2])
        if reason == "skip":
            return order, tokens
        self.decision["llm_requested"] = True
        try:
            refined, extra = await self.calls.rerank_evidence(query, [excerpts[i] for i in order])
        except RuntimeError:
            return order, tokens
        self.decision["llm_applied"] = True
        return [order[i] for i in refined], tokens + extra
