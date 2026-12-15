from __future__ import annotations

from frameproof_api.schemas.analysis import (
    AnalysisResultPayload,
    ConclusionItem,
    EvidenceItem,
)
from frameproof_api.services.agent import (
    EvidenceVerifier,
    format_timestamp_ms,
    render_analysis_markdown,
)
from frameproof_api.services.agent.verifier import SegmentView


def _sample_segments() -> list[SegmentView]:
    return [
        SegmentView(
            start_ms=0,
            end_ms=60_000,
            transcript="本季度用户活跃度增长 15%，系统支持分片上传并且允许断点续传。",
            ocr_texts=("Q3 活跃增长 +15%", "分片上传：每片 5MB"),
        ),
        SegmentView(
            start_ms=60_000,
            end_ms=120_000,
            transcript="接下来讲解二叉树前序遍历，顺序是根节点、左子树、右子树。",
            ocr_texts=("前序遍历：Root -> Left -> Right",),
        ),
    ]


def test_verifier_passes_grounded_result_and_renders_timestamps() -> None:
    verifier = EvidenceVerifier()
    result = AnalysisResultPayload(
        title="课程与数据复盘",
        summary="总结季度增长和二叉树遍历要点。",
        conclusions=[
            ConclusionItem(claim="本季度用户活跃度增长 15%，支持分片上传", evidence_indexes=[0]),
            ConclusionItem(
                claim="二叉树前序遍历顺序为根节点、左子树、右子树",
                evidence_indexes=[1],
            ),
        ],
        evidence=[
            EvidenceItem(
                timestamp_ms=12_000,
                source="ASR+OCR",
                quote="本季度用户活跃度增长 15% / 分片上传：每片 5MB",
            ),
            EvidenceItem(
                timestamp_ms=75_000,
                source="ASR",
                quote="二叉树前序遍历，顺序是根节点、左子树、右子树",
            ),
        ],
        suggestions=["复习前序遍历代码实现"],
    )

    report = verifier.verify(result, _sample_segments())
    assert report.passed is True
    assert report.citation_match_rate == 1.0
    assert report.claim_binding_rate == 1.0
    assert report.contradicted_claims == 0
    assert report.missing_claims == 0

    md = render_analysis_markdown(result, report)
    assert "核验提示" not in md
    assert "[00:12]" in md
    assert "[01:15]" in md
    assert format_timestamp_ms(3_661_000) == "1:01:01"


def test_verifier_catches_fabricated_quote_and_wrong_timestamp() -> None:
    verifier = EvidenceVerifier()
    result = AnalysisResultPayload(
        title="幻觉测试",
        conclusions=[
            ConclusionItem(claim="系统采用区块链存储视频", evidence_indexes=[0]),
        ],
        evidence=[
            EvidenceItem(
                timestamp_ms=300_000,  # out of range!
                source="ASR",
                quote="系统采用区块链存储视频",
            ),
        ],
    )

    report = verifier.verify(result, _sample_segments())
    assert report.passed is False
    assert report.invalid_evidence_indexes == [0]
    assert report.missing_claims == 1

    md = render_analysis_markdown(result, report)
    assert "核验提示" in md
    assert "⚠️" in md


def test_verifier_catches_numeric_and_antonym_contradictions() -> None:
    verifier = EvidenceVerifier()
    result = AnalysisResultPayload(
        title="冲突测试",
        conclusions=[
            ConclusionItem(claim="本季度用户活跃度增长 80%", evidence_indexes=[0]),
            ConclusionItem(claim="系统禁止断点续传", evidence_indexes=[1]),
        ],
        evidence=[
            EvidenceItem(timestamp_ms=10_000, source="ASR", quote="本季度用户活跃度增长 15%"),
            EvidenceItem(
                timestamp_ms=20_000,
                source="ASR",
                quote="系统支持分片上传并且允许断点续传",
            ),
        ],
    )

    report = verifier.verify(result, _sample_segments())
    assert report.passed is False
    assert report.citation_match_rate == 1.0
    assert report.contradicted_claims == 2
    assert [a.status for a in report.assessments] == ["CONTRADICTED", "CONTRADICTED"]


def test_verifier_marks_unrelated_claim_as_unverified() -> None:
    verifier = EvidenceVerifier()
    result = AnalysisResultPayload(
        title="无关结论测试",
        conclusions=[
            ConclusionItem(claim="火星探测器成功着陆红色星球", evidence_indexes=[0]),
        ],
        evidence=[
            EvidenceItem(
                timestamp_ms=65_000,
                source="OCR",
                quote="前序遍历：Root -> Left -> Right",
            ),
        ],
    )

    report = verifier.verify(result, _sample_segments())
    assert report.passed is False
    assert report.unverified_claims == 1
    assert report.assessments[0].status == "UNVERIFIED"


def test_analysis_payload_coerces_dict_quiz_items_to_strings() -> None:
    payload = AnalysisResultPayload.model_validate(
        {
            "title": "二分查找学习笔记",
            "conclusions": [{"claim": "闭区间需要写 left <= right", "evidence_indexes": [0]}],
            "evidence": [{"timestamp_ms": 10000, "source": "ASR", "quote": "闭区间"}],
            "sections": {
                "quiz": [
                    {
                        "question": "闭区间二分循环条件是什么？",
                        "answer": "left <= right",
                        "evidence_indexes": [0],
                    }
                ]
            },
        }
    )
    assert len(payload.sections["quiz"]) == 1
    assert "闭区间二分循环条件是什么？" in payload.sections["quiz"][0]
    assert "left <= right" in payload.sections["quiz"][0]

