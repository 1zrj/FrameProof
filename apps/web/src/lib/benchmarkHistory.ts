import { access, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { active, sizeOf, validConfig, validId, type Job } from "./benchmarkJobs.ts";

export const runs = path.resolve(process.cwd(), "../api/benchmarks/data/runs");
export async function getJob(id: string): Promise<Job | null> {
  if (!validId(id)) return null;
  try {
    const status: Job = JSON.parse(await readFile(path.join(runs, id, "status.json"), "utf8"));
    if (
      status.id !== id ||
      !validConfig(status.config) ||
      status.size !== sizeOf(status.config) ||
      !Number.isFinite(status.updated) ||
      !Number.isFinite(status.created) ||
      !Number.isInteger(status.done) ||
      !status.metrics ||
      !["queued", "running", "failed", "completed", "cancelled"].includes(status.state)
    )
      return null;
    const total = status.size * status.config.methods.length;
    if (
      status.done < 0 ||
      status.done > total ||
      (status.state === "completed" && status.done !== total)
    )
      return null;
    if (active(status)) {
      if (Date.now() - status.updated > 300_000)
        return {
          ...status,
          state: "failed",
          stage: "任务中断",
          error: "进度超过 5 分钟未更新，请检查运行环境。",
        };
      status.cancelling = await access(path.join(runs, id, "cancel")).then(
        () => true,
        () => false,
      );
    }
    return status;
  } catch {
    return null;
  }
}
export async function history() {
  const ids = await readdir(runs).catch(() => [] as string[]);
  const jobs = await Promise.all(ids.filter(validId).map(getJob));
  return jobs.filter((j): j is Job => j !== null).sort((a, b) => b.created - a.created);
}
