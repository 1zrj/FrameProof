import type { Threshold } from "./benchmark.ts";

export const localMethods = ["bm25", "frameproof_local"];
export const runMethods = [...localMethods, "adaptive", "full", "bge", "dynamic", "cascade"];
export const chatModels = ["deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen3-8B"];
export const embeddingModels = ["BAAI/bge-m3", "BAAI/bge-large-zh-v1.5"];
export const datasetNames = {
  both: "全部数据集",
  tutorialvqa: "TutorialVQA",
  lecturebench: "LectureBench",
};
export type Config = {
  dataset: keyof typeof datasetNames;
  sample: 23 | 150;
  methods: string[];
  llm: string;
  embedding: string;
  timeout: number;
  queryLimit: number;
  rerankLimit: number;
  confirmed: boolean;
};
export const defaults: Config = {
  dataset: "both",
  sample: 23,
  methods: localMethods,
  llm: chatModels[0],
  embedding: embeddingModels[0],
  timeout: 6,
  queryLimit: 3,
  rerankLimit: 10,
  confirmed: false,
};
export const sizeOf = (c: Config) =>
  c.dataset === "both"
    ? c.sample
    : c.dataset === "tutorialvqa"
      ? c.sample === 150
        ? 100
        : 15
      : c.sample === 150
        ? 50
        : 8;
export const needsProvider = (c: Config) => c.methods.some((m) => !localMethods.includes(m));
export type Job = {
  id: string;
  config: Config;
  size: number;
  created: number;
  updated: number;
  done: number;
  stage: string;
  state: "queued" | "running" | "completed" | "cancelled" | "failed";
  error?: string;
  cancelling?: boolean;
  last?: { id: string; method: string; ms: number; degraded: boolean };
  metrics: Record<
    string,
    {
      count: number;
      answerable: number;
      median: number;
      cost: number | null;
      degraded: number;
      scores: Partial<Record<Threshold, { r1: number; r5: number }>>;
    }
  >;
};
export const active = (j: Job) => j.state === "queued" || j.state === "running";
export const validId = (id: string) => /^job-[a-f0-9]{32}$/.test(id);
export const jobLabel = (j: Job) =>
  datasetNames[j.config.dataset] +
  " · " +
  (j.config.sample === 23 ? "试点集" : "开发集") +
  " · " +
  j.id.slice(-6);

export function validConfig(o: unknown): o is Config {
  if (!o || typeof o !== "object") return false;
  const c = o as Config;
  const inRange = (n: number, min: number, max: number) => Number.isInteger(n) && n >= min && n <= max;
  return (
    Object.keys(c).every((k) => Object.hasOwn(defaults, k)) &&
    typeof c.dataset === "string" &&
    Object.hasOwn(datasetNames, c.dataset) &&
    [23, 150].includes(c.sample) &&
    Array.isArray(c.methods) &&
    c.methods.length > 0 &&
    new Set(c.methods).size === c.methods.length &&
    c.methods.every((m) => runMethods.includes(m)) &&
    chatModels.includes(c.llm) &&
    embeddingModels.includes(c.embedding) &&
    inRange(c.timeout, 2, 60) &&
    inRange(c.queryLimit, 1, 5) &&
    inRange(c.rerankLimit, 2, 16) &&
    typeof c.confirmed === "boolean" &&
    (!needsProvider(c) || c.confirmed)
  );
}
