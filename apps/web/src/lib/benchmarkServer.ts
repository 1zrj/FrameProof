import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import type { Batch, Row, Run, Span } from "./benchmark.ts";
import { getJob, history } from "./benchmarkHistory.ts";
import { jobLabel, type Job } from "./benchmarkJobs.ts";

// Only the fixed archive and validated, completed worker jobs may be inspected.
const root = path.resolve(process.cwd(), "../api/benchmarks");
const batch = (id: string, label: string, kind: Batch["kind"], ...variants: string[]): Batch => ({
  id,
  label,
  kind,
  variants,
  size: kind === "pilot" ? 23 : 150,
});
const batches = [
  batch("adaptive-service150", "分场景服务验收", "service", "adaptive"),
  batch("cascade150", "按需精排对照", "paired", "full", "dynamic", "cascade"),
  batch("dynamic150", "动态改写对照", "paired", "full", "bge", "dynamic"),
  batch(
    "ablation150",
    "六组消融实验",
    "paired",
    "full",
    "no_vector",
    "no_multi",
    "no_rerank",
    "no_mmr",
    "bm25",
  ),
  batch("cascade150/standalone", "按需精排独立复跑", "repeat", "cascade"),
  batch("dynamic150/standalone", "动态改写独立复跑", "repeat", "dynamic"),
  batch("retrieval-full-verified", "完整流程复核", "pilot", "bm25", "frameproof_full"),
  batch("retrieval-full", "完整流程首轮", "pilot", "bm25", "frameproof_full"),
  batch("retrieval", "本地检索首轮", "pilot", "bm25", "frameproof_local"),
];
const runFile = (b: Batch, file: string) => path.join(root, "data/runs", b.id, file);
async function json(file: string) {
  return JSON.parse(await readFile(file, "utf8"));
}

function jobBatch(job: Job): Batch {
  return {
    id: job.id,
    label: jobLabel(job),
    size: job.size,
    kind: "online",
    created: job.created,
    variants: job.config.methods,
    dataset: job.config.dataset,
    sample: job.config.sample,
  };
}

export async function archive() {
  const found = await Promise.all(
    batches.map(async (b) => {
      try {
        const file = await stat(runFile(b, "results.jsonl"));
        return file.isFile() ? [{ ...b, created: file.mtimeMs }] : [];
      } catch {
        return [];
      }
    }),
  );
  return found.flat();
}

export async function catalog(): Promise<Batch[]> {
  const [old, jobs] = await Promise.all([archive(), history()]);
  return [...old, ...jobs.filter((j) => j.state === "completed").map(jobBatch)];
}

type Rates = { input: number; output: number; cached: number };
function cost(r: Row, price?: Rates) {
  if (["bm25", "frameproof_local"].includes(r.method)) return 0;
  const u = r.trace.usage;
  if (!price || !u || u.unknown_usage) return null;
  const cached = u.cached_tokens ?? 0;
  return (
    (((u.input_tokens ?? 0) - cached) * price.input +
      cached * price.cached +
      (u.output_tokens ?? 0) * price.output) /
    1e6
  );
}

export async function loadRun(id: string): Promise<Run> {
  const job = await getJob(id);
  const b = job?.state === "completed" ? jobBatch(job) : batches.find((b) => b.id === id);
  if (!b) throw new Error("Unknown run");
  const folder = path.join(root, "data/runs", b.id.split("/")[0]);
  const [raw, manifest, summary, config] = await Promise.all([
    readFile(runFile(b, "results.jsonl"), "utf8"),
    json(path.join(root, (b.sample ?? b.size) === 150 ? "ablation150.json" : "pilot.json")),
    json(path.join(folder, "summary.json")),
    b.kind === "paired" || b.kind === "repeat" ? json(path.join(folder, "config.json")) : null,
  ]);
  const ids: string[] =
    b.dataset && b.dataset !== "both"
      ? manifest[b.dataset].case_ids
      : [...manifest.tutorialvqa.case_ids, ...manifest.lecturebench.case_ids];
  const expected = new Set(b.variants.flatMap((method) => ids.map((key) => method + "|" + key)));
  const rows = raw
    .trim()
    .split(/\r?\n/)
    .map((line) => {
      const r: Row = JSON.parse(line);
      if (
        !expected.delete(r.method + "|" + r.case_id) ||
        !r.case_id.startsWith(r.dataset + ":") ||
        !r.case_id.startsWith(r.video_id + ":") ||
        !Array.isArray(r.hits) ||
        !Number.isFinite(r.latency_ms) ||
        typeof r.question !== "string" ||
        (r.answerable &&
          !["0.3", "0.5"].every((k) => {
            const score = r.thresholds[k as "0.3" | "0.5"];
            return (
              score?.targets.length &&
              score.matched_ranks.length === score.targets.length &&
              ["recall@1", "recall@5", "complete@5", "mrr@5", "ndcg@5"].every((m) =>
                Number.isFinite(score.metrics[m]),
              )
            );
          }))
      )
        throw new Error("Invalid benchmark record");
      const {
        query_count,
        candidate_count,
        rewrite_count,
        dense_queries,
        strategy,
        estimated_tokens,
        reranker,
        rerank_model,
        gate,
        llm_rerank_calls,
        degraded,
        full_path,
      } = r.trace;
      return {
        case_id: r.case_id,
        dataset: r.dataset,
        method: r.method,
        video_id: r.video_id,
        task: r.task,
        question: r.question,
        answerable: r.answerable,
        latency_ms: r.latency_ms,
        cost: cost(r, summary.price_cny_per_million),
        hits: r.hits,
        thresholds: r.thresholds,
        trace: {
          query_count,
          candidate_count,
          rewrite_count,
          dense_queries,
          strategy,
          estimated_tokens,
          reranker,
          rerank_model,
          gate,
          llm_rerank_calls,
          degraded,
          full_path,
        },
      };
    });
  if (expected.size || ids.length !== b.size) throw new Error("Partial run");
  const order = new Map(ids.map((key, i) => [key, i]));
  rows.sort((a, b) => order.get(a.case_id)! - order.get(b.case_id)!);
  return {
    ...b,
    rows,
    timeout: summary.timeout_s ?? config?.settings.timeout_seconds ?? null,
    boundary: summary.threshold_minutes ?? null,
    model: config?.settings.llm ?? summary.config?.llm ?? null,
  };
}

// Keep captions on the server until a particular question is opened.
type Segment = Span & { video_id: string; transcript: string };
const captions = new Map<string, { mtime: number; data: Map<string, Segment[]> }>();
async function loadCaptions(folder: string, dataset: string) {
  const file = path.join(root, "data", folder, dataset, "segments.jsonl");
  const mtime = (await stat(file)).mtimeMs;
  const cached = captions.get(file);
  if (cached?.mtime === mtime) return cached.data;
  const data = new Map<string, Segment[]>();
  for (const line of (await readFile(file, "utf8")).trim().split(/\r?\n/)) {
    const s: Segment = JSON.parse(line);
    if (!data.has(s.video_id)) data.set(s.video_id, []);
    data.get(s.video_id)!.push(s);
  }
  captions.set(file, { mtime, data });
  return data;
}
export async function excerpts(id: string, key: string) {
  const run = await loadRun(id);
  const records = run.rows.filter((r) => r.case_id === key);
  if (!records.length) throw new Error("Unknown sample");
  const { video_id, dataset } = records[0];
  if (dataset !== "tutorialvqa" && dataset !== "lecturebench") throw new Error("Unknown dataset");
  const segments = (await loadCaptions((run.sample ?? run.size) === 150 ? "all" : "pilot", dataset)).get(
    video_id,
  );
  if (!segments?.length) throw new Error("Missing transcript");
  const result: Record<string, string> = {};
  for (const row of records) {
    for (const score of Object.values(row.thresholds)) {
      for (const target of score.targets) {
        const k = "gold:" + target.start_ms + "-" + target.end_ms;
        if (k in result) continue;
        result[k] = segments
          .filter((s) =>
            dataset === "tutorialvqa"
              ? s.start_ms === target.start_ms && s.end_ms === target.end_ms
              : s.end_ms > target.start_ms && s.start_ms < target.end_ms,
          )
          .map((s) => s.transcript.trim())
          .join(" ");
      }
    }
    for (const hit of row.hits) {
      const k = hit.start_ms + "-" + hit.end_ms;
      if (k in result) continue;
      // LectureBench buckets sentences by their start time. TutorialVQA uses exact segments.
      result[k] = segments
        .filter((s) =>
          dataset === "tutorialvqa"
            ? s.start_ms === hit.start_ms && s.end_ms === hit.end_ms
            : s.start_ms >= hit.start_ms && s.start_ms < hit.end_ms,
        )
        .map((s) => s.transcript.trim())
        .join(" ");
    }
  }
  return result;
}
