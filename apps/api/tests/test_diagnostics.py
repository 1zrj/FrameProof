from __future__ import annotations

from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import AgentPlan, AnalysisResultPayload, CriticFeedback
from frameproof_api.services.agent.verifier import EvidenceVerifier


def report(reviews, duration=200_000):
    from frameproof_api.services.agent.diagnostics import quality_diagnostics

    segments = [
        VideoSegment(start_ms=0, end_ms=60000, transcript="准确率为 80%", ocr_texts=[]),
        VideoSegment(start_ms=50000, end_ms=100000, transcript="", ocr_texts=["Beta 模型"]),
        VideoSegment(start_ms=160000, end_ms=220000, transcript="结尾", ocr_texts=[]),
    ]
    result = AnalysisResultPayload.model_validate(
        {
            "title": "示例",
            "conclusions": [
                {"claim": "准确率为 80%", "evidence_indexes": [0]},
                {"claim": "准确率为 95%", "evidence_indexes": [0]},
                {"claim": "推理成本", "evidence_indexes": [1]},
                {"claim": "无效引文", "evidence_indexes": [2, 99]},
            ],
            "evidence": [
                {"timestamp_ms": 1000, "source": "ASR", "quote": "准确率为 80%"},
                {"timestamp_ms": 70000, "source": "OCR", "quote": "Beta 模型"},
                {"timestamp_ms": 175000, "source": "ASR", "quote": "不存在"},
                {"timestamp_ms": 5000, "source": "ASR", "quote": "准确率为 80%"},
            ],
        }
    )
    verification = EvidenceVerifier().verify(result, segments)
    assert verification.claim_binding_rate == 0.75 and verification.timestamp_coverage_rate == 1
    critique = CriticFeedback.model_validate({"passed": False, "task_reviews": reviews})
    return quality_diagnostics(
        AgentPlan(tasks=["提取准确率", "解释推理成本"]),
        result,
        verification,
        critique,
        segments,
        duration,
    )


def test_quality_separates_binding_from_support_and_unions_only_valid_time_ranges():
    data = report(
        [
            {
                "task_index": 1,
                "status": "partial",
                "claim_indexes": [2, 2, 100, -1],
                "reason": "缺少量化结果",
            },
            {"task_index": 0, "status": "completed", "claim_indexes": [0], "reason": "完成"},
        ]
    )
    assert data["claim_support_rate"] == 0.25
    assert data["task_completion_rate"] == 0.5
    assert data["time_coverage_rate"] == 0.5 and data["covered_ms"] == 100000
    assert data["duration_ms"] == 200000
    assert [a["status"] for a in data["claims"]] == [
        "DIRECT",
        "CONTRADICTED",
        "UNVERIFIED",
        "MISSING",
    ]
    assert data["claims"][3]["evidence_indexes"] == [2]
    assert [e["matched"] for e in data["evidence"]] == [True, True, False, True]
    assert [t["status"] for t in data["tasks"]] == ["completed", "partial"]
    assert data["tasks"][1]["claim_indexes"] == [2]
    assert data["tasks"][1]["reason"] == "缺少量化结果"


def test_incomplete_duplicate_or_bad_task_reviews_never_become_success():
    duplicate = {"task_index": 0, "status": "completed", "claim_indexes": [0], "reason": "ok"}
    for reviews in ([], [duplicate, duplicate], [{"status": "unknown"}], None, [42]):
        data = report(reviews, None)
        assert data["task_completion_rate"] is None
        assert data["time_coverage_rate"] is None
        assert all(t["status"] == "unknown" for t in data["tasks"])
    data = report([duplicate], 80000)
    assert data["task_completion_rate"] is None
    assert data["tasks"][0]["status"] == "completed"
    assert data["time_coverage_rate"] == 1 and data["covered_ms"] == 80000
