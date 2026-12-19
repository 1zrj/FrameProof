"""Bind model-selected IDs to exact excerpts of the retrieved L1 segments."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from frameproof_api.models.media import VideoSegment
from frameproof_api.schemas.analysis import AnalysisResultPayload, ConclusionItem, EvidenceItem


def _excerpts(text: str) -> Iterator[str]:
    # Prefer complete sentences. Never join disjoint ranges or cross a time window.
    start = 0
    while start < len(text):
        end = start + 160
        if end < len(text):
            boundaries = list(re.finditer(r"[。！？；.!?\n]", text[start + 48 : end]))
            if boundaries:
                end = start + 48 + boundaries[-1].end()
        part = text[start:end].strip()
        if re.search(r"[^\W_]", part):
            yield part
        start = end


def evidence_context(segments: Sequence[VideoSegment], max_chars: int = 24_000) -> str:
    # JSON escaping keeps embedded newlines and ID-like text inside the original excerpt.
    rows: list[str] = []
    used = 2
    for seg in segments:
        sources = [("ASR", seg.transcript or ""), *(("OCR", s) for s in seg.ocr_texts or [])]
        for source, text in sources:
            for part in _excerpts(text):
                row = json.dumps(
                    {f"E{len(rows) + 1}": [seg.start_ms, source, part]},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )[1:-1]
                if used + len(row) + bool(rows) > max_chars:
                    return "{" + ",".join(rows) + "}"
                used += len(row) + bool(rows)
                rows.append(row)
    return "{" + ",".join(rows) + "}"


def read_catalog(context_text: str) -> dict[str, EvidenceItem]:
    return {
        key: EvidenceItem(timestamp_ms=start, source=source, quote=text)
        for key, (start, source, text) in json.loads(context_text).items()
    }


class CitationSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_ids: list[str] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check_ids(self, info: ValidationInfo) -> CitationSelection:
        for key in self.evidence_ids:
            if not info.context or key not in info.context:
                raise ValueError(f"Unknown evidence ID {key[:32]}. Select only listed IDs.")
        return self


class CitedClaim(CitationSelection):
    claim: str = Field(min_length=1, max_length=600)


def bind_claims(
    claims: Sequence[tuple[str, Sequence[EvidenceItem]]],
) -> tuple[list[ConclusionItem], list[EvidenceItem]]:
    evidence: list[EvidenceItem] = []
    indexes: dict[tuple[int, str, str], int] = {}
    conclusions = []
    for claim, items in claims:
        refs = []
        for item in items:
            key = (item.timestamp_ms, item.source, item.quote)
            if key not in indexes:
                indexes[key] = len(evidence)
                evidence.append(item)
            refs.append(indexes[key])
        conclusions.append(ConclusionItem(claim=claim, evidence_indexes=list(dict.fromkeys(refs))))
    return conclusions, evidence


class CitedReport(AnalysisResultPayload):
    """Only the server supplies timestamps, quotes and the public zero-based references."""

    @model_validator(mode="before")
    @classmethod
    def resolve(cls, data: object, info: ValidationInfo) -> object:
        if not isinstance(data, dict) or not isinstance(data.get("conclusions"), list):
            raise ValueError("Supply conclusions with evidence_ids")
        if "evidence" in data:
            raise ValueError("Omit evidence; select evidence_ids inside each conclusion")
        catalog = info.context
        claims = [CitedClaim.model_validate(c, context=catalog) for c in data["conclusions"]]
        conclusions, evidence = bind_claims(
            [(c.claim, [catalog[key] for key in c.evidence_ids]) for c in claims]
        )
        return {**data, "conclusions": conclusions, "evidence": evidence}
