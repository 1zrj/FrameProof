import type { AnalysisJobOut, JobSummary } from "./types";

export function preferredJob(jobs: JobSummary[]): JobSummary | undefined {
  return jobs.find((job) => job.status === "running" || job.status === "queued") ?? jobs[0];
}

export function taskSnapshot(job: AnalysisJobOut, routeReason?: string) {
  return {
    jobId: job.id,
    mediaId: job.media_id,
    goal: job.goal,
    mode: job.mode,
    routeReason,
    status: job.status,
    stage: job.stage,
    message: job.status === "running" ? "正在恢复任务进度…" : "任务已入队，等待执行…",
    reconnectingAttempt: 0,
    plan: job.plan_json ?? null,
    resultMarkdown: job.result_json?.markdown ?? null,
    evaluation: job.evaluation_json ?? null,
    trace: job.trace_json ?? null,
    errorMessage: job.error_message ?? null,
    startedAt: Date.parse(job.created_at),
  };
}
