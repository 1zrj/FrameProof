export const methods: Record<string, string> = {
  adaptive: "分场景动态检索",
  full: "完整流程",
  dynamic: "动态改写 + BGE",
  cascade: "按需 LLM 精排",
  bge: "固定改写 + BGE",
  bm25: "BM25",
  no_vector: "关闭向量",
  no_multi: "关闭多查询",
  no_rerank: "关闭精排",
  no_mmr: "关闭 MMR",
  frameproof_local: "本地混合检索",
  frameproof_full: "完整流程",
};
export const tasks: Record<string, string> = {
  localization: "教程定位",
  text: "课程单段",
  "multi-hop": "课程多跳",
  unanswerable: "不可答",
};
export const datasets = { tutorialvqa: "短教程", lecturebench: "长课" };
export const statuses: Record<string, string> = {
  complete: "全部命中",
  partial: "部分命中",
  miss: "未命中",
  negative: "不可答",
};
export type Threshold = "0.3" | "0.5";
export type Span = { start_ms: number; end_ms: number };
export type Hit = Span & { rank: number; score: number; source: string };
export type Scores = {
  metrics: Record<string, number>;
  targets: Span[];
  matched_ranks: (number | null)[];
};
export type Trace = {
  query_count: number;
  candidate_count: number;
  rewrite_count?: number;
  dense_queries?: number;
  strategy?: string;
  estimated_tokens?: number;
  reranker: string;
  rerank_model?: string | null;
  gate?:
    string | { reason: string; top_scores?: number[]; llm_requested: boolean; llm_applied: boolean };
  llm_rerank_calls?: number;
  degraded: boolean;
  full_path?: boolean;
  usage?: Record<string, number>;
};
export type Row = {
  case_id: string;
  method: string;
  dataset: keyof typeof datasets;
  video_id: string;
  task: string;
  question: string;
  answerable: boolean;
  latency_ms: number;
  cost: number | null;
  trace: Trace;
  hits: Hit[];
  thresholds: Partial<Record<Threshold, Scores>>;
};
export type Batch = {
  id: string;
  label: string;
  size: number;
  variants: string[];
  kind: "service" | "paired" | "repeat" | "pilot" | "online";
  sample?: 23 | 150;
  dataset?: keyof typeof datasets | "both";
  created?: number;
};
export type Run = Batch & {
  rows: Row[];
  timeout: number | null;
  model: string | null;
  boundary: number | null;
};

export const degraded = (r: Row) => r.trace.degraded || r.trace.full_path === false;
export function status(r: Row, t: Threshold) {
  if (!r.answerable) return "negative";
  const value = r.thresholds[t]!.metrics["recall@5"];
  return value === 1 ? "complete" : value > 0 ? "partial" : "miss";
}

export function aggregate(rows: Row[], t: Threshold) {
  const positives = rows.filter((r) => r.answerable);
  const mean = (key: string) =>
    positives.length
      ? positives.reduce((sum, r) => sum + r.thresholds[t]!.metrics[key], 0) / positives.length
      : null;
  const times = rows.map((r) => r.latency_ms).sort((a, b) => a - b);
  const n = times.length;
  return {
    n,
    positives: positives.length,
    r1: mean("recall@1"),
    r5: mean("recall@5"),
    complete: mean("complete@5"),
    mrr: mean("mrr@5"),
    ndcg: mean("ndcg@5"),
    p50: n ? (times[Math.floor((n - 1) / 2)] + times[Math.floor(n / 2)]) / 2 : null,
    p95: n ? times[Math.ceil(n * 0.95) - 1] : null,
    cost: n && rows.every((r) => r.cost !== null) ? rows.reduce((s, r) => s + r.cost!, 0) : null,
    degraded: rows.filter(degraded).length,
    videos: new Set(rows.map((r) => r.video_id)).size,
  };
}
export const percent = (v: number | null) => (v === null ? "—" : Number((v * 100).toFixed(2)) + "%");
export const seconds = (ms: number | null) =>
  ms === null ? "—" : ms < 10 ? ms.toFixed(2) + " ms" : (ms / 1000).toFixed(2) + " s";
export const money = (v: number | null) => (v === null ? "未记录" : "¥" + v.toFixed(4));
export function timestamp(ms: number) {
  const sec = Math.floor(ms / 1000);
  const pad = (v: number) => String(v).padStart(2, "0");
  return (
    (sec >= 3600 ? Math.floor(sec / 3600) + ":" : "") +
    pad(Math.floor(sec / 60) % 60) +
    ":" +
    pad(sec % 60)
  );
}
export function tiou(a: Span, b: Span) {
  const intersection = Math.max(0, Math.min(a.end_ms, b.end_ms) - Math.max(a.start_ms, b.start_ms));
  return intersection / (a.end_ms - a.start_ms + b.end_ms - b.start_ms - intersection);
}
export function caseMatches(r: Row, t: Threshold, task: string, filter: string, query: string) {
  if (task && r.task !== task && r.dataset !== task) return false;
  if (
    filter === "degraded"
      ? !degraded(r)
      : filter === "late"
        ? !(
            r.answerable &&
            !r.thresholds[t]!.metrics["recall@1"] &&
            r.thresholds[t]!.metrics["recall@5"]
          )
        : filter && status(r, t) !== filter
  )
    return false;
  return [r.question, r.case_id, r.video_id]
    .join(" ")
    .toLowerCase()
    .includes(query.trim().toLowerCase());
}
