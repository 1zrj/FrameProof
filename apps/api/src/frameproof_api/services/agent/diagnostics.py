"""Read-only measurements for the final report and each shared execution round."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import (
    AgentPlan,
    AnalysisResultPayload,
    CriticFeedback,
    VerificationReport,
)


def round_diagnostics(
    segments: Sequence[VideoSegment],
    verification: VerificationReport,
    critique: CriticFeedback,
    *,
    refreshed: bool,
    resumed: bool,
    critic_available: bool,
) -> dict[str, Any]:
    # Limit the preview in stored jobs and terminal SSE events.
    previews = []
    for segment in segments[:24]:
        parts = [segment.transcript or "", *(segment.ocr_texts or [])]
        previews.append(
            {
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "snippet": " ".join(parts).strip()[:100],
            }
        )
    return {
        "refreshed": refreshed,
        "resumed": resumed,
        "critic_available": critic_available,
        "verified": verification.passed,
        "passed": critique.passed,
        "invalid_citations": len(verification.invalid_evidence_indexes),
        "conflicts": verification.contradicted_claims,
        "missing_requirements": [r[:160] for r in critique.missing_requirements[:8]],
        "feedback": critique.feedback[:400],
        "segment_count": len(segments),
        "segments": previews,
    }


def _coverage(
    segments: Sequence[VideoSegment],
    timestamps: set[int],
    duration_ms: int | None,
) -> int:
    # Match the verifier's first containing segment, including its video-end exception.
    ranges = set()
    for ts in timestamps:
        s = next((s for s in segments if s.start_ms <= ts < s.end_ms), None)
        if s is None and segments and ts == segments[-1].end_ms:
            s = segments[-1]
        if s:
            end = min(s.end_ms, duration_ms) if duration_ms else s.end_ms
            ranges.add((max(0, s.start_ms), end))
    covered = right = 0
    for start, end in sorted(ranges):
        covered += max(0, end - max(right, start))
        right = max(right, end)
    return covered


def quality_diagnostics(
    plan: AgentPlan,
    result: AnalysisResultPayload,
    verification: VerificationReport,
    critique: CriticFeedback,
    segments: Sequence[VideoSegment],
    duration_ms: int | None,
) -> dict[str, Any]:
    invalid = set(verification.invalid_evidence_indexes)
    evidence = [
        {**e.model_dump(), "matched": i not in invalid} for i, e in enumerate(result.evidence)
    ]
    timestamps = {e.timestamp_ms for i, e in enumerate(result.evidence) if i not in invalid}
    covered = _coverage(segments, timestamps, duration_ms)
    assessments = {a.claim_index: a for a in verification.assessments}
    claims = []
    for i, item in enumerate(result.conclusions):
        check = assessments.get(i)
        refs = dict.fromkeys(item.evidence_indexes)
        claims.append(
            {
                "claim": item.claim,
                "status": check.status if check else "MISSING",
                "reason": check.reason if check else "",
                "evidence_indexes": [j for j in refs if 0 <= j < len(evidence)],
                "invalid_references": sum(j < 0 or j >= len(evidence) for j in refs),
            }
        )
    tasks = []
    for i, title in enumerate(plan.tasks):
        entries = [r for r in critique.task_reviews if r.task_index == i]
        review = entries[0] if len(entries) == 1 else None
        refs = dict.fromkeys(review.claim_indexes) if review else {}
        tasks.append(
            {
                "title": title,
                "status": review.status if review else "unknown",
                "reason": review.reason if review else "",
                "claim_indexes": [j for j in refs if 0 <= j < len(claims)],
            }
        )
    completed = sum(t["status"] == "completed" for t in tasks)
    supported = sum(c["status"] == "DIRECT" for c in claims)
    return {
        "claim_support_rate": round(supported / len(claims), 4) if claims else None,
        "task_completion_rate": round(completed / len(tasks), 4)
        if tasks and all(t["status"] != "unknown" for t in tasks)
        else None,
        "time_coverage_rate": round(covered / duration_ms, 4) if duration_ms else None,
        "duration_ms": duration_ms,
        "covered_ms": covered,
        "claims": claims,
        "tasks": tasks,
        "evidence": evidence,
    }
