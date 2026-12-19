import math

import pytest

from benchmarks.datasets.schema import Case, Evidence, Fact, Segment
from benchmarks.metrics.retrieval import score, tiou
from benchmarks.runners.local import METHODS, build_video, search
from benchmarks.runners.retrieval import aggregate, evaluate, load_pilot


def span(start, end):
    return Evidence(start_ms=start, end_ms=end, source="ASR")


def target(*spans, alternatives=None):
    return Case(
        case_id="sample",
        video_id="tutorialvqa:sample",
        split="dev",
        question="planet",
        task_type="localization" if spans else "unanswerable",
        answerable=bool(spans),
        annotation="human",
        required_facts=[
            Fact(id=str(i), evidence=[s], alternatives=alternatives or [])
            for i, s in enumerate(spans)
        ],
    )


def test_exact_threshold_touching_and_empty():
    assert tiou(span(1, 5), span(5, 10)) == 0
    assert tiou(span(0, 10), span(5, 15)) == pytest.approx(1 / 3)
    case = target(span(0, 10))
    candidates = [span(0, 5)]
    hit = score(case, candidates, candidates, 0.5)["metrics"]
    assert hit["recall@1"] == hit["ndcg@5"] == hit["mrr@5"] == 1
    assert hit["precision@5"] == 0.2
    empty = score(case, [], candidates, 0.5)["metrics"]
    assert empty["oracle_recall@5"] == 1
    assert empty["recall@5"] == empty["duplicate@5"] == empty["top1_tiou"] == 0
    assert score(case, [span(0, 4)], [span(0, 4)], 0.5)["metrics"]["oracle_recall@5"] == 0


def test_ranking_discount_and_deduplication():
    first, second = span(0, 10), span(20, 30)
    hits = [span(10, 20), first, span(0, 9), second]
    result = score(target(first, second), hits, hits, 0.5)
    assert result["matched_ranks"] == [2, 4]
    m = result["metrics"]
    assert m["recall@1"] == 0 and m["recall@5"] == m["complete@5"] == 1
    assert m["mrr@5"] == 0.5 and m["precision@5"] == 0.4 and m["duplicate@5"] == 0.25
    assert m["ndcg@5"] == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    )
    miss = score(target(second), [first] * 5 + [second], hits, 0.5)
    assert miss["metrics"]["mrr@5"] == 0


def test_broad_hit_cannot_cover_two_hops_and_can_be_reassigned():
    first, second = span(0, 10), span(10, 20)
    case = target(first, second)
    hits = [span(0, 20), first]
    assert score(case, hits[:1], hits, 0.5)["metrics"]["recall@5"] == 0.5
    assert score(case, hits, hits, 0.5)["matched_ranks"] == [2, 1]


def test_alternatives_are_not_extra_required_hits_or_mixable():
    a, b, c, d = [span(i, i + 10) for i in range(0, 40, 10)]
    case = target(a, alternatives=[[b]])
    assert score(case, [b], [b], 0.5)["metrics"]["complete@5"] == 1
    assert score(case, [b, a], [a, b], 0.5)["metrics"]["precision@5"] == 0.2
    case.required_facts = [Fact(id="f", evidence=[a, b], alternatives=[[c, d]])]
    assert score(case, [a, d], [a, b, c, d], 0.5)["metrics"]["recall@5"] == 0.5


def test_tampered_pilot(tmp_path):
    (tmp_path / "segments.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="pilot mismatch"):
        load_pilot(tmp_path, {"sha256": {"segments.jsonl": "unmatched"}})


def test_minute_windows_use_caption_starts_and_clip_last():
    vid = "lecturebench:test"
    video = build_video(
        vid,
        [
            Segment(video_id=vid, start_ms=i, end_ms=i + 10, transcript="caption")
            for i in (0, 1000, 60000)
        ],
    )
    assert [s.start_ms for s in video.segments] == [0, 60000]
    assert video.segments[-1].end_ms == 60010
    assert video.segments[0].transcript == "caption\ncaption"


@pytest.mark.parametrize("method", METHODS)
async def test_in_memory_pipeline_keeps_both_boundaries_and_no_answer_separate(method):
    case = target(span(0, 10))
    video = build_video(
        case.video_id,
        [
            Segment(video_id=case.video_id, start_ms=0, end_ms=i, transcript="planet")
            for i in [10, 40]
        ],
    )
    hits, trace = await search(video, "planet", method)
    assert {(h["start_ms"], h["end_ms"]) for h in hits} == {(0, 10), (0, 40)}
    assert trace["model_calls"] == 0 and not trace["degraded"]
    positive = await evaluate("tutorialvqa", method, video, case)
    negative = await evaluate("tutorialvqa", method, video, target())
    assert negative["failures"] == ["nonempty_on_unanswerable"]
    assert aggregate([negative])["thresholds"] == {}
    assert aggregate([positive, negative])["thresholds"]["0.5"]["recall@5"] == 1
    negative_case = target()
    negative_case.question = "unrelated"
    empty = await evaluate("tutorialvqa", method, video, negative_case)
    assert aggregate([negative, empty])["refusal_proxy"] == 0.5


def test_live_path_requires_all_stages():
    from benchmarks.runners.full import complete

    trace = dict(
        degraded=False,
        reranker="model",
        rewrite_count=2,
        query_count=3,
        dense_queries=3,
        dense_hits=4,
    )
    assert complete(trace)
    for missing in [
        {"degraded": True},
        {"reranker": "local"},
        {"dense_queries": 2},
        {"dense_hits": 0},
        {"rewrite_count": 0},
        {"query_count": 1, "dense_queries": 1},
    ]:
        assert not complete({**trace, **missing})


async def test_live_evaluator_only_sends_video_and_question_and_flags_fallback():
    from unittest.mock import AsyncMock

    case = target(span(0, 10))
    video = build_video(
        case.video_id, [Segment(video_id=case.video_id, start_ms=0, end_ms=10, transcript="planet")]
    )
    live = AsyncMock()
    live.search.return_value = ([], {"full_path": False, "degraded": True, "retried": [{}]})
    row = await evaluate("tutorialvqa", "frameproof_full", video, case, live=live)
    live.search.assert_awaited_once_with(video, case.question)
    assert "incomplete_path" in row["failures"]
    assert aggregate([row])["retries"] == aggregate([row])["incomplete"] == 1
