import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { access, mkdir, open, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import type { NextApiRequest, NextApiResponse } from "next";
import { active, validConfig, sizeOf, type Config, type Job } from "@/lib/benchmarkJobs";
import { getJob, history, runs } from "@/lib/benchmarkHistory";

export const config = { api: { bodyParser: { sizeLimit: "4kb" } } };

async function launch(input: Config) {
  const id = "job-" + randomUUID().replaceAll("-", "");
  const folder = path.join(runs, id);
  const api = path.resolve(runs, "../../..");
  const python = path.join(
    api,
    ".venv",
    process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
  );
  await access(python);
  await mkdir(folder);
  const job: Job = {
    id,
    config: input,
    created: Date.now(),
    updated: Date.now(),
    size: sizeOf(input),
    done: 0,
    state: "queued",
    stage: "等待启动",
    metrics: {},
  };
  const file = path.join(folder, "status.json");
  await writeFile(file, JSON.stringify(job), { flag: "wx" });
  const failed = async () => {
    const last = await getJob(id);
    if (last && active(last))
      await writeFile(
        file,
        JSON.stringify({
          ...last,
          updated: Date.now(),
          state: "failed",
          stage: "启动失败",
          error: "评测进程意外退出，请检查 Python 环境与项目依赖。",
        }),
      );
  };
  // Fixed executable and module. User selections are never interpreted as command arguments.
  try {
    const child = spawn(python, ["-m", "benchmarks.online", id], {
      cwd: api,
      windowsHide: true,
      stdio: "ignore",
      shell: false,
      detached: process.platform !== "win32",
    });
    await new Promise<void>((ok, fail) => {
      child.once("spawn", ok);
      child.once("error", fail);
    });
    child.once("exit", () => {
      void failed().catch(() => {});
    });
    child.unref();
    return job;
  } catch (e) {
    await failed();
    throw e;
  }
}

export default async function handler(req: NextApiRequest, res: NextApiResponse) {
  res.setHeader("Cache-Control", "private, no-store");
  const host = req.headers.host ?? "";
  const local = ["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(req.socket.remoteAddress ?? "");
  if (!local || !/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i.test(host))
    return res.status(403).json({ error: "运行评测仅允许本机访问。" });
  if (req.method === "GET") return res.json(await history());
  if (req.method !== "POST") return res.status(405).end();
  if (
    !["http://" + host, "https://" + host].includes(req.headers.origin ?? "") ||
    req.headers["x-frameproof-benchmark"] !== "1" ||
    !req.headers["content-type"]?.startsWith("application/json")
  )
    return res.status(403).json({ error: "请从本机评测中心发起请求。" });
  if (typeof req.body?.cancel === "string") {
    const job = await getJob(req.body.cancel);
    if (!job || !active(job)) return res.status(409).json({ error: "任务已结束或不存在。" });
    await writeFile(path.join(runs, job.id, "cancel"), "");
    return res.json({ ...job, cancelling: true });
  }
  if (!validConfig(req.body)) return res.status(400).json({ error: "配置无效，或未确认外部模型调用。" });
  await mkdir(runs, { recursive: true });
  const lock = path.join(runs, ".submitting");
  const handle = await open(lock, "wx").catch(() => null);
  if (!handle) {
    // The submission lock is only held until spawn. Recover from a server crash in that window.
    const info = await stat(lock).catch(() => null);
    if (info && Date.now() - info.mtimeMs > 60_000) await rm(lock, { force: true });
    return res.status(409).json({ error: "正在提交其他任务，请稍后重试。" });
  }
  try {
    if ((await history()).some(active))
      return res.status(409).json({ error: "已有评测正在运行，请等待完成。" });
    return res.status(202).json(await launch(req.body));
  } catch {
    return res.status(503).json({ error: "无法启动评测，请检查 apps/api/.venv 与评测目录权限。" });
  } finally {
    await handle.close();
    await rm(lock, { force: true });
  }
}
