import type { AnalysisTrace, QualityReport, VerificationReport } from "./types";

export function percent(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value < 0 || value > 1) return "—";
  return `${Math.round(value * 1000) / 10}%`;
}

export function claimCounts(claims: QualityReport["claims"]) {
  const counts = { DIRECT: 0, UNVERIFIED: 0, CONTRADICTED: 0, MISSING: 0 };
  for (const claim of claims) counts[claim.status]++;
  return counts;
}

export function qualityMetrics(
  evaluation?: VerificationReport | null, trace?: AnalysisTrace | null,
) {
  const q = trace?.quality;
  return [
    { label: "引文匹配率", value: evaluation?.citation_match_rate,
      help: "在对应时间和来源中匹配原文的引文占比" },
    { label: "结论支持率", value: q?.claim_support_rate,
      help: "通过原文、数字与极性规则核验的结论占比" },
    { label: "任务完成率", value: q?.task_completion_rate,
      help: "末轮评审判定已完成的任务占比，有任务未评估时留空" },
    { label: "时间段覆盖率", value: q?.time_coverage_rate,
      help: "匹配引文所在片段去重后占视频总时长的比例，局部提问可能较低" },
  ];
}
