import { useEffect, useState } from "react";
import { Send } from "lucide-react";
import { SafeMarkdown } from "@/components/SafeMarkdown";
import { api } from "@/lib/api";
import { followUpSources } from "@/lib/followUpSources";
import type { AnalysisJobOut, FollowUpMessageOut } from "@/lib/types";
import { seekSource, videoSource } from "./source";
import { message } from "./tasks";

export function Report({ job, source }: { job: AnalysisJobOut; source: string }) {
  const [messages, setMessages] = useState<FollowUpMessageOut[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [seekError, setSeekError] = useState("");
  const original = videoSource(source, true);

  useEffect(() => {
    let stopped = false;
    api.listFollowUps(job.media_id, job.goal, job.mode)
      .then((rows) => { if (!stopped) setMessages(rows); })
      .catch((e) => { if (!stopped) setError(message(e)); })
      .finally(() => { if (!stopped) setBusy(false); });
    return () => { stopped = true; };
  }, [job.media_id, job.goal, job.mode]);

  function seek(seconds: number) {
    setSeekError("");
    void seekSource(source, seconds).catch((e) => setSeekError(message(e)));
  }

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim() || busy) return;
    setError("");
    setBusy(true);
    try {
      const reply = await api.askFollowUp(job.media_id, question.trim(), job.goal, job.mode);
      setMessages((rows) => [...rows, reply]);
      setQuestion("");
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-4 break-words">
      {seekError && (
        <button role="alert" onClick={() => setSeekError("")}
          className="sticky top-2 z-10 w-full rounded-lg border border-warning bg-surface p-3 text-left text-xs text-warning">
          {seekError} ×
        </button>
      )}
      <p className="text-xs text-text-muted">
        点击时间戳可定位原网页中的视频。{" "}
        {original && <a href={original} target="_blank" rel="noreferrer" className="text-accent-secondary">打开原视频</a>}
      </p>
      {job.status === "completed_with_warnings" && (
        <p className="text-warning">部分结论未通过校验，请对照视频核实。</p>
      )}
      <SafeMarkdown markdown={job.result_json?.markdown ?? ""} onSeek={seek} />
      {messages.map((row) => (
        <div className="space-y-3 border-t border-border pt-4" key={row.id}>
          <p className="font-semibold text-accent">{row.question}</p>
          <SafeMarkdown markdown={row.answer} onSeek={seek} />
          {followUpSources(row.citations_json).map(({ ms, label, snippet }) => (
            <button key={ms} onClick={() => seek(ms / 1000)}
              className="block w-full rounded-lg bg-surface p-2 text-left text-xs text-accent-secondary hover:bg-surface-2">
              {label} · {Math.floor(ms / 60000)}:{String(Math.floor(ms / 1000) % 60).padStart(2, "0")} {snippet}
            </button>
          ))}
        </div>
      ))}
      {error && <p role="alert" className="text-danger">{error}</p>}
      <form onSubmit={ask} className="sticky bottom-0 flex gap-2 bg-bg py-3">
        <input aria-label="追问" placeholder="针对视频继续提问…" maxLength={500}
          className="min-w-0 flex-1 rounded-xl border border-border-input bg-surface p-3"
          value={question} disabled={busy} onChange={(e) => setQuestion(e.target.value)} />
        <button aria-label="发送" disabled={busy || !question.trim()}
          className="rounded-xl bg-accent p-3 text-on-accent disabled:opacity-50">
          <Send size={18} />
        </button>
      </form>
    </section>
  );
}
