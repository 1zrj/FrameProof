"""Temporal retrieval metrics. Gold intervals never enter the retriever."""

import math
from itertools import product

from benchmarks.datasets.schema import Case, Interval

THRESHOLDS = (0.3, 0.5)
K = 5


def tiou(a: Interval, b: Interval) -> float:
    overlap = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
    return overlap / (a.end_ms - a.start_ms + b.end_ms - b.start_ms - overlap)


def _match(rows: list[list[float]], threshold: float) -> dict[int, int]:
    """Augment in rank order so each prefix has maximum one-to-one coverage."""
    owners: dict[int, int] = {}

    def assign(hit: int, seen: set[int]) -> bool:
        for gold, score in enumerate(rows[hit]):
            if score < threshold or gold in seen:
                continue
            seen.add(gold)
            if gold not in owners or assign(owners[gold], seen):
                owners[gold] = hit
                return True
        return False

    for i in range(len(rows)):
        assign(i, set())
        if len(owners) == min(K, len(rows[i])):
            break
    return owners


def _dcg(ranks: list[int]) -> float:
    return sum(1 / math.log2(rank + 1) for rank in ranks)


def score(case: Case, hits: list[Interval], candidates: list[Interval], threshold: float) -> dict:
    """Choose a consistent alternative per fact, never mix parts of two alternatives."""
    if not case.answerable:
        raise ValueError("unanswerable cases have no temporal targets")
    hits = hits[:K]
    options = [[fact.evidence, *fact.alternatives] for fact in case.required_facts]
    layouts = []
    relevant = set()
    for groups in product(*options):
        spans = [span for group in groups for span in group]
        n = len(spans)
        rows = [[tiou(hit, s) for s in spans] for hit in hits]
        relevant.update(i for i, row in enumerate(rows) if max(row) >= threshold)
        matched = _match(rows, threshold)
        ranks = sorted(i + 1 for i in matched.values())
        overlaps = [[tiou(c, s) for s in spans] for c in candidates]
        possible = _match(overlaps, threshold)
        metrics = {
            "recall@1": int(1 in ranks) / n,
            "recall@5": len(ranks) / n,
            "precision@5": len(ranks) / K,
            "mrr@5": 1 / ranks[0] if ranks else 0.0,
            "ndcg@5": _dcg(ranks) / _dcg(list(range(1, min(n, K) + 1))),
            "complete@5": int(len(ranks) == n),
            "oracle_recall@5": len(possible) / n,
            "top1_tiou": max(rows[0]) if rows else 0.0,
            "best_tiou@5": max((max(row) for row in rows), default=0.0),
        }
        layouts.append(
            {
                "metrics": metrics,
                "target_count": n,
                "matched_ranks": [matched[i] + 1 if i in matched else None for i in range(n)],
                "targets": [s.model_dump() for s in spans],
                "max_candidate_tiou": [
                    max((row[i] for row in overlaps), default=0.0) for i in range(n)
                ],
            }
        )
    best = max(layouts, key=lambda x: (x["metrics"]["recall@5"], x["metrics"]["ndcg@5"]))
    # The oracle and single-result metrics do not depend on which layout wins at K.
    for key in ("oracle_recall@5", "recall@1", "mrr@5", "top1_tiou", "best_tiou@5"):
        best["metrics"][key] = max(x["metrics"][key] for x in layouts)
    credited = sum(r is not None for r in best["matched_ranks"])
    best["metrics"]["duplicate@5"] = (len(relevant) - credited) / max(1, len(hits))
    return best
