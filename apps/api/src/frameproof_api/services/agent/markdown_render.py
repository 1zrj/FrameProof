from __future__ import annotations

from frameproof_api.schemas.analysis import AnalysisResultPayload, VerificationReport


def format_timestamp_ms(ms: int) -> str:
    total_seconds = max(0, ms // 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def render_analysis_markdown(
    result: AnalysisResultPayload,
    verification: VerificationReport,
) -> str:
    lines: list[str] = []

    if not verification.passed:
        lines.append(
            "> **核验提示**：部分结论或引文未完全通过确定性时间戳校验"
            f"（引文匹配率 {verification.citation_match_rate:.0%}，"
            f"冲突 {verification.contradicted_claims} / "
            f"待核验 {verification.unverified_claims} / "
            f"缺证据 {verification.missing_claims}），请点击时间戳核对原始视频。"
        )
        lines.append("")

    lines.append(f"# {result.title}")
    lines.append("")

    if result.summary.strip():
        lines.append(result.summary.strip())
        lines.append("")

    lines.append("## 核心结论")
    lines.append("")
    for item in result.conclusions:
        tags = []
        for idx in item.evidence_indexes:
            if 0 <= idx < len(result.evidence):
                ts = format_timestamp_ms(result.evidence[idx].timestamp_ms)
                tags.append(f"[{ts}]")
        suffix = f" {' '.join(tags)}" if tags else ""
        lines.append(f"- {item.claim}{suffix}")
    lines.append("")

    if result.sections:
        for heading, bullets in result.sections.items():
            if not bullets:
                continue
            lines.append(f"## {heading}")
            lines.append("")
            for bullet in bullets:
                lines.append(f"- {bullet}")
            lines.append("")

    lines.append("## 时间戳证据")
    lines.append("")
    for idx, ev in enumerate(result.evidence):
        ts = format_timestamp_ms(ev.timestamp_ms)
        marker = " ⚠️" if idx in verification.invalid_evidence_indexes else ""
        lines.append(f"- [{ts}] `{ev.source}` {ev.quote}{marker}")
    lines.append("")

    if result.suggestions:
        lines.append("## 后续建议")
        lines.append("")
        for sug in result.suggestions:
            lines.append(f"- {sug}")
        lines.append("")

    return "\n".join(lines).strip()
