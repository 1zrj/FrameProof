import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { TERMINAL_JOB_STATUSES, type AnalysisJobOut, type UrlImportJobOut } from "@/lib/types";

export function message(error: unknown) {
  return error instanceof Error ? error.message : "请求失败，请稍后重试。";
}

type Snapshot = {
  imported: UrlImportJobOut;
  analysis?: AnalysisJobOut;
};

// Store only job IDs. Reopening a panel must never enqueue paid work.
export function useTask(userId: string) {
  const key = "frameproof:panel:" + userId;
  const [ids, setIds] = useState(() => localStorage.getItem(key) || "");
  const [snapshot, setSnapshot] = useState<Snapshot>();
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);

  function select(next?: Snapshot) {
    const value = next ? [next.imported.job_id, next.analysis?.id].join("/") : "";
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
    setIds(value);
    setSnapshot(next);
    setError("");
  }

  useEffect(() => {
    if (!ids) return;
    const [importId, analysisId] = ids.split("/");
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    let imported: UrlImportJobOut;
    async function poll() {
      try {
        if (!imported || !TERMINAL_JOB_STATUSES.has(imported.status)) {
          imported = await api.getUrlImportStatus(importId);
        }
        if (stopped) return;
        const analysis = analysisId ? await api.getAnalysisJob(analysisId) : undefined;
        if (stopped) return;
        if (analysis && analysis.media_id !== imported.media_id) throw new Error("任务与视频不匹配。");
        setSnapshot({ imported, analysis });
        if (!TERMINAL_JOB_STATUSES.has((analysis ?? imported).status)) {
          timer = setTimeout(poll, 2500);
        }
      } catch (e) {
        if (!stopped) setError(message(e));
      }
    }
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [ids, retry]);

  return {
    hasTask: !!ids, snapshot, select, error,
    refresh() { setError(""); setRetry((n) => n + 1); },
  };
}
