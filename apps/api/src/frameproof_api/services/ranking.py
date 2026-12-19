"""Ranking primitives keyed by the unique start time of a segment within one video."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice, pairwise, zip_longest

_TOKENS = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u3400-\u9fff]+")
_SPLIT = re.compile(r"[,;，。；、？?！!\n]|以及|并且|(?<=\w)和(?=\w)|\b(?:and|versus|vs)\b", re.I)


def tokens(text: str) -> Iterator[str]:
    for word in _TOKENS.findall(text.casefold()):
        if word.isascii() or len(word) < 2:
            yield word
        else:
            for a, b in pairwise(word):
                yield a + b


def query_variants(original: str, rewrites: Sequence[str], limit: int) -> list[str]:
    """Keep the original query and fill unused slots with independent clauses."""
    result: dict[str, str] = {}
    clauses = _SPLIT.split(original)
    for raw in [original, *rewrites, *(clauses if len(clauses) > 1 else [])]:
        query = " ".join(raw.split()).strip(" ，。；？?!")
        if not query or (result and len(query) < 2):
            continue
        if result:
            query = query[:180]
        result.setdefault(query.casefold(), query)
        if len(result) >= limit:
            break
    return list(result.values())


def reciprocal_rank_fusion(routes: Iterable[Iterable[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for route in routes:
        for rank, start in enumerate(dict.fromkeys(route), 1):
            scores[start] += 1.0 / (k + rank)
    return dict(scores)


class LexicalIndex:
    """Per-video BM25 statistics shared by the original query and all its variants."""

    def __init__(self, documents: dict[int, str]):
        self.texts = {key: text.casefold() for key, text in documents.items()}
        self.freq = {key: Counter(tokens(text)) for key, text in self.texts.items()}
        self.lengths = {key: counts.total() for key, counts in self.freq.items()}
        n = len(documents)
        self.mean = sum(self.lengths.values()) / max(n, 1) or 1
        df = Counter(term for counts in self.freq.values() for term in counts)
        self.idf = {term: math.log1p((n - hits + 0.5) / (hits + 0.5)) for term, hits in df.items()}

    def rank(self, query: str) -> list[tuple[int, float]]:
        phrase = query.strip().casefold()
        if not phrase:
            return []
        terms = list(dict.fromkeys(tokens(phrase)))[:48]
        scored = []
        for key, counts in self.freq.items():
            norm = 1.2 * (0.25 + 0.75 * self.lengths[key] / self.mean)
            score = sum(
                self.idf[t] * counts[t] * 2.2 / (counts[t] + norm) for t in terms if t in counts
            )
            if phrase in self.texts[key]:
                score += 2.0
            if score > 0:
                scored.append((key, score))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))


def diversify(scores: dict[int, float], texts: dict[int, str], *, weight: float) -> list[int]:
    """Greedy MMR on L1 token sets. Compare each candidate to each selection only once."""
    if weight == 1:
        return sorted(scores, key=lambda key: (-scores[key], key))
    terms = {key: set(tokens(texts[key])) for key in scores}
    penalty = dict.fromkeys(scores, 0.0)
    ordered = []
    while penalty:
        best = max(
            penalty,
            key=lambda key: (weight * scores[key] - (1 - weight) * penalty[key], scores[key], -key),
        )
        ordered.append(best)
        del penalty[best]
        for key in penalty:
            overlap = len(terms[best] & terms[key])
            union = len(terms[best]) + len(terms[key]) - overlap
            penalty[key] = max(penalty[key], overlap / max(1, union))
    return ordered


class CandidatePool:
    """Fuse independent sparse and dense rankings in the same L1 time coordinate system."""

    def __init__(
        self,
        texts: dict[int, str],
        summaries: dict[int, str],
        windows: dict[int, list[int]],
        limit: int,
    ):
        self.raw = LexicalIndex(texts)
        self.summaries = LexicalIndex(summaries)
        self.windows = windows
        self.limit = limit
        self.routes: list[list[int]] = []
        self.matches: dict[int, str] = {}
        self.lexical: dict[int, float] = {}
        self.semantic: dict[int, float] = {}

    def add(self, query: str, dense: Sequence[tuple[int, float]]) -> None:
        raw = dict(self.raw.rank(query))
        if raw:
            self.routes.append(list(raw)[: self.limit])
            peak = max(raw.values())
            for start, score in raw.items():
                if score / peak > self.lexical.get(start, 0):
                    self.lexical[start] = score / peak
                    self.matches[start] = query

        for semantic, ranking in ((False, self.summaries.rank(query)), (True, dense)):
            groups = []
            for window, score in ranking:
                starts = self.windows.get(window, [])
                matched = [s for s in starts if s in raw]
                # An L2 match without a verbatim L1 match can still surface a paraphrase.
                children = sorted(matched or starts, key=lambda s: -raw.get(s, 0))
                if semantic:
                    for start in children:
                        self.semantic[start] = max(score, self.semantic.get(start, 0))
                if children:
                    groups.append(children)
                if len(groups) >= self.limit:
                    break
            # Give each relevant window a turn before taking its next segment.
            interleaved = (t for row in zip_longest(*groups) for t in row if t is not None)
            route = list(islice(interleaved, self.limit))
            if route:
                self.routes.append(route)

    def ranked(self, original: str) -> dict[int, float]:
        fused = reciprocal_rank_fusion(self.routes)
        if not fused:
            return {}
        peak = max(fused.values())
        query = original.casefold()
        # Re-score the fused candidates against original evidence before model reranking.
        scores = {
            start: 0.40 * votes / peak
            + 0.32 * self.lexical.get(start, 0)
            + 0.18 * (query in self.raw.texts[start])
            + 0.10 * self.semantic.get(start, 0)
            for start, votes in fused.items()
        }
        top = sorted(scores, key=lambda s: (-scores[s], s))[: self.limit]
        return {s: scores[s] for s in top}
