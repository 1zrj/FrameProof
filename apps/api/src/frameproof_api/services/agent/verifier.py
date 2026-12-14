from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import (
    AnalysisResultPayload,
    ClaimAssessment,
    EvidenceItem,
    VerificationReport,
)

_NORM_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?%?")
_EN_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

# Opposite polarity pairs frequently flipped by hallucinating summaries
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("增长", "减少"),
    ("上升", "下降"),
    ("提升", "降低"),
    ("增加", "减少"),
    ("允许", "禁止"),
    ("支持", "不支持"),
    ("开启", "关闭"),
    ("成功", "失败"),
    ("免费", "收费"),
    ("推荐", "不推荐"),
    ("必须", "不需要"),
    ("正确", "错误"),
    ("increase", "decrease"),
    ("allow", "forbid"),
    ("enabled", "disabled"),
    ("success", "failed"),
)

_NEGATION_MARKERS: tuple[str, ...] = (
    "不",
    "未",
    "没有",
    "并非",
    "禁止",
    "不要",
    "无",
    "not ",
    "never ",
)


@dataclass(frozen=True, slots=True)
class SegmentView:
    start_ms: int
    end_ms: int
    transcript: str
    ocr_texts: tuple[str, ...]

    @classmethod
    def from_orm(cls, seg: VideoSegment) -> SegmentView:
        return cls(
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            transcript=seg.transcript or "",
            ocr_texts=tuple(seg.ocr_texts or ()),
        )


def _normalize(text: str) -> str:
    return _NORM_STRIP_RE.sub("", text.lower())


def _extract_numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _extract_tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = set(_EN_WORD_RE.findall(lowered))
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _has_antonym_conflict(claim: str, evidence_text: str) -> str | None:
    c_low = claim.lower()
    e_low = evidence_text.lower()
    for pos, neg in _ANTONYM_PAIRS:
        if pos in c_low and neg in e_low and pos not in e_low:
            return f"Polarity conflict: claim uses '{pos}' while evidence says '{neg}'."
        if neg in c_low and pos in e_low and neg not in e_low:
            return f"Polarity conflict: claim uses '{neg}' while evidence says '{pos}'."
    return None


def _has_negation_flip(claim: str, evidence_text: str) -> bool:
    c_low = claim.lower()
    e_low = evidence_text.lower()
    c_neg = any(m in c_low for m in _NEGATION_MARKERS)
    e_neg = any(m in e_low for m in _NEGATION_MARKERS)
    return c_neg != e_neg


class EvidenceVerifier:
    """Deterministic anti-hallucination verifier for Video Agent outputs.

    Verifies every EvidenceItem against real VideoSegment windows (timestamp range,
    literal normalized quote substring, numeric fidelity) and checks every ConclusionItem
    for valid binding, numeric/polarity contradictions, and lexical grounding.
    """

    def verify(
        self,
        result: AnalysisResultPayload,
        segments: Sequence[VideoSegment | SegmentView],
    ) -> VerificationReport:
        views = [
            seg if isinstance(seg, SegmentView) else SegmentView.from_orm(seg)
            for seg in segments
        ]

        valid_evidence_map: dict[int, EvidenceItem] = {}
        invalid_evidence_indexes: list[int] = []
        valid_timestamps = 0

        for idx, item in enumerate(result.evidence):
            seg = self._find_segment(views, item.timestamp_ms)
            if seg is not None:
                valid_timestamps += 1
            if seg is not None and self._quote_matches_segment(item, seg):
                valid_evidence_map[idx] = item
            else:
                invalid_evidence_indexes.append(idx)

        assessments: list[ClaimAssessment] = []
        bound_claims = 0
        contradicted = 0
        unverified = 0
        missing = 0

        for c_idx, conclusion in enumerate(result.conclusions):
            valid_refs = [
                valid_evidence_map[e_idx]
                for e_idx in conclusion.evidence_indexes
                if e_idx in valid_evidence_map
            ]
            if not valid_refs:
                missing += 1
                assessments.append(
                    ClaimAssessment(
                        claim_index=c_idx,
                        status="MISSING",
                        reason="Conclusion has no valid verified evidence reference.",
                    )
                )
                continue

            bound_claims += 1
            combined_evidence = " ".join(ev.quote for ev in valid_refs)
            assessment = self._assess_claim(c_idx, conclusion.claim, combined_evidence)
            assessments.append(assessment)

            if assessment.status == "CONTRADICTED":
                contradicted += 1
            elif assessment.status == "UNVERIFIED":
                unverified += 1

        total_ev = len(result.evidence)
        total_claims = len(result.conclusions)
        citation_match_rate = round(len(valid_evidence_map) / total_ev, 4) if total_ev else 0.0
        timestamp_coverage_rate = round(valid_timestamps / total_ev, 4) if total_ev else 0.0
        claim_binding_rate = round(bound_claims / total_claims, 4) if total_claims else 0.0

        passed = (
            not invalid_evidence_indexes
            and contradicted == 0
            and unverified == 0
            and missing == 0
            and total_ev > 0
            and total_claims > 0
        )

        return VerificationReport(
            passed=passed,
            citation_match_rate=citation_match_rate,
            claim_binding_rate=claim_binding_rate,
            timestamp_coverage_rate=timestamp_coverage_rate,
            contradicted_claims=contradicted,
            unverified_claims=unverified,
            missing_claims=missing,
            invalid_evidence_indexes=invalid_evidence_indexes,
            assessments=assessments,
        )

    def _find_segment(
        self,
        segments: Sequence[SegmentView],
        timestamp_ms: int,
    ) -> SegmentView | None:
        for seg in segments:
            if seg.start_ms <= timestamp_ms < seg.end_ms:
                return seg
        # Allow exact video-end boundary on the final segment
        if segments and timestamp_ms == segments[-1].end_ms:
            return segments[-1]
        return None

    def _quote_matches_segment(self, item: EvidenceItem, seg: SegmentView) -> bool:
        norm_quote = _normalize(item.quote)
        if not norm_quote:
            return False

        asr_raw = seg.transcript
        ocr_raw = " ".join(seg.ocr_texts)
        asr_norm = _normalize(asr_raw)
        ocr_norm = _normalize(ocr_raw)

        if item.source == "ASR":
            source_raw, source_norm = asr_raw, asr_norm
            matched = norm_quote in source_norm
        elif item.source == "OCR":
            source_raw, source_norm = ocr_raw, ocr_norm
            matched = norm_quote in source_norm
        else:
            # ASR+OCR supports either "speech / ocr" format or combined substring
            source_raw = f"{asr_raw} {ocr_raw}"
            combined_norm = _normalize(source_raw)
            if "/" in item.quote:
                parts = [_normalize(p) for p in item.quote.split("/") if _normalize(p)]
                matched = bool(parts) and all(
                    (p in asr_norm or p in ocr_norm) for p in parts
                )
            else:
                matched = norm_quote in combined_norm

        if not matched:
            return False

        quote_nums = _extract_numbers(item.quote)
        if quote_nums and not quote_nums.issubset(_extract_numbers(source_raw)):
            return False
        return True

    def _assess_claim(
        self,
        claim_index: int,
        claim: str,
        evidence_text: str,
    ) -> ClaimAssessment:
        # 1. Numeric contradiction check
        claim_nums = _extract_numbers(claim)
        ev_nums = _extract_numbers(evidence_text)
        if claim_nums and ev_nums and not claim_nums.issubset(ev_nums):
            return ClaimAssessment(
                claim_index=claim_index,
                status="CONTRADICTED",
                reason=(
                    f"Numeric mismatch: claim has {sorted(claim_nums)} "
                    f"vs evidence {sorted(ev_nums)}."
                ),
            )

        # 2. Explicit antonym conflict check
        antonym_err = _has_antonym_conflict(claim, evidence_text)
        if antonym_err:
            return ClaimAssessment(
                claim_index=claim_index,
                status="CONTRADICTED",
                reason=antonym_err,
            )

        # 3. Direct substring match with polarity guard
        norm_claim = _normalize(claim)
        norm_ev = _normalize(evidence_text)
        if norm_claim and norm_claim in norm_ev:
            if _has_negation_flip(claim, evidence_text):
                return ClaimAssessment(
                    claim_index=claim_index,
                    status="CONTRADICTED",
                    reason="Negation polarity flipped relative to evidence.",
                )
            return ClaimAssessment(
                claim_index=claim_index,
                status="DIRECT",
                reason="Claim directly matches verified evidence text.",
            )

        # 4. Token overlap + polarity guard for faithful paraphrases
        claim_tokens = _extract_tokens(claim)
        ev_tokens = _extract_tokens(evidence_text)
        if not claim_tokens or not ev_tokens:
            return ClaimAssessment(
                claim_index=claim_index,
                status="UNVERIFIED",
                reason="Insufficient lexical tokens to verify claim against evidence.",
            )

        overlap = len(claim_tokens & ev_tokens) / len(claim_tokens)
        if overlap >= 0.30:
            if _has_negation_flip(claim, evidence_text):
                return ClaimAssessment(
                    claim_index=claim_index,
                    status="CONTRADICTED",
                    reason="Negation polarity flipped relative to evidence.",
                )
            return ClaimAssessment(
                claim_index=claim_index,
                status="DIRECT",
                reason=f"Grounded in verified evidence (overlap={overlap:.2f}).",
            )

        return ClaimAssessment(
            claim_index=claim_index,
            status="UNVERIFIED",
            reason=f"Low lexical overlap ({overlap:.2f}) with cited evidence.",
        )
