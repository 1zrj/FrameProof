"""Shared short-video query routing and BGE cross-encoder protocol."""

import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from openai import APIError, AsyncOpenAI

ODDS_RATIO = 3.0
RERANKER = "BAAI/bge-reranker-v2-m3"
MIN_WORDS = 25
COMPOUND = re.compile(
    r"\b(?:compare|contrast|versus|differences? between|relationship between|"
    r"(?:and|then|or)\s+(?:how|what|why|when|where|which|who))\b",
    re.I,
)
_ZH_COMPOUND = re.compile(
    r"对比|比较|区别|异同|差异|关系|分别|(?:以及|并且|同时|然后|并)(?:如何|为什么|怎么|哪些|什么)"
)


def needs_multi(query: str) -> bool:
    return (
        len(query.split()) >= MIN_WORDS
        or query.count("?") + query.count("？") >= 2
        or bool(COMPOUND.search(query) or _ZH_COMPOUND.search(query))
    )


def gate(query: str, best_index: int, first: float, second: float) -> str:
    """Treat BGE's bounded scores as ranking signals, not calibrated probabilities."""
    if needs_multi(query):
        return "complex"
    if best_index != 0:
        return "disagree"
    # Equivalent to a gap <= log(3) in logits, including ties at either boundary.
    if first * (1 - second) <= ODDS_RATIO * second * (1 - first):
        return "close"
    return "skip"


def parse_ranking(data: dict[str, Any], count: int) -> list[int]:
    try:
        results = data["results"]
        scores = {}
        for result in results:
            idx, score = result["index"], result["relevance_score"]
            if (
                type(idx) is not int
                or idx in scores
                or type(score) not in (int, float)
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("invalid rerank result")
            scores[idx] = score
        if sorted(scores) != list(range(count)):
            raise ValueError("incomplete rerank result")
        return sorted(scores, key=lambda i: (-scores[i], i))
    except (TypeError, KeyError) as exc:
        raise ValueError("malformed rerank response") from exc


def rerank_tokens(data: dict[str, Any]) -> int:
    usage = ((data.get("meta") or {}).get("billed_units") or {}).get("input_tokens", 0)
    return usage if type(usage) is int and usage >= 0 else 0


@runtime_checkable
class DedicatedReranker(Protocol):
    async def rank_with_scores(
        self, query: str, excerpts: Sequence[str]
    ) -> tuple[list[int], int, list[float]]: ...


async def request_ranking(
    client: AsyncOpenAI, query: str, excerpts: Sequence[str], model: str = RERANKER
) -> tuple[list[int], int, list[float]]:
    try:
        data = await client.post(
            "/rerank",
            cast_to=object,
            body={
                "model": model,
                "query": query,
                "documents": list(excerpts),
                "top_n": len(excerpts),
                "return_documents": False,
            },
        )
    except APIError as exc:
        raise RuntimeError("BGE rerank failed") from exc
    if not isinstance(data, dict):
        raise ValueError("malformed rerank response")
    order = parse_ranking(data, len(excerpts))
    scores = {item["index"]: item["relevance_score"] for item in data["results"]}
    return order, rerank_tokens(data), [scores[i] for i in order]
