"use client";

import { useEffect, useRef, useState } from "react";
import { Check, Copy, Download, FileText, Loader2, RefreshCw, X } from "lucide-react";

import { ApiError, api } from "@/lib/api";
import { subscribeMediaEvents } from "@/lib/sse";
import { TERMINAL_JOB_STATUSES, type MediaOut } from "@/lib/types";

interface TranscriptDrawerProps {
  media: MediaOut | null;
  demoMode?: boolean;
  onClose: () => void;
}

export function TranscriptDrawer({ media, demoMode = false, onClose }: TranscriptDrawerProps) {
  const abortRef = useRef<AbortController | null>(null);
  const [transcript, setTranscript] = useState<string>("");
  const [status, setStatus] = useState<string>("idle");
  const [message, setMessage] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    abortRef.current?.abort();
    if (!media) return;

    setError(null);
    if (demoMode || media.transcript_text) {
      setTranscript(media.transcript_text || "（Demo 模式下暂无语音文字）");
      setStatus("completed");
      setMessage("转写完成");
      return;
    }

    setTranscript("");
    setStatus("loading");
    setMessage("正在查询历史转写结果…");

    let cancelled = false;
    api
      .getTranscriptionStatus(media.id)
      .then((job) => {
        if (cancelled) return;
        const text =
          (job.result_json &&
            typeof job.result_json === "object" &&
            "transcript" in job.result_json &&
            String((job.result_json as { transcript?: unknown }).transcript || "")) ||
          "";
        if (text) setTranscript(text);
        setStatus(job.status);
        setMessage(job.stage);
        if (!TERMINAL_JOB_STATUSES.has(job.status)) {
          attachStream(media.id);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatus("idle");
          setMessage("");
        }
      });

    return () => {
      cancelled = true;
      abortRef.current?.abort();
    };
  }, [media, demoMode]);

  function attachStream(mediaId: string) {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    void subscribeMediaEvents({
      url: `/api/media/${mediaId}/transcribe/events`,
      signal: ac.signal,
      onEvent: (ev) => {
        setStatus(ev.status);
        setMessage(ev.message);
        if (ev.result_markdown) setTranscript(ev.result_markdown);
        if (ev.error_message) setError(ev.error_message);
      },
      onTerminalError: (msg) => {
        setStatus("failed");
        setError(msg);
      },
    });
  }

  async function handleStartTranscribe() {
    if (!media || demoMode) return;
    setError(null);
    setStatus("queued");
    setMessage("正在提交全文 ASR 转写任务…");
    try {
      const job = await api.startTranscription(media.id);
      setStatus(job.status);
      const text =
        (job.result_json &&
          typeof job.result_json === "object" &&
          "transcript" in job.result_json &&
          String((job.result_json as { transcript?: unknown }).transcript || "")) ||
        "";
      if (text) {
        setTranscript(text);
        return;
      }
      if (!TERMINAL_JOB_STATUSES.has(job.status)) {
        attachStream(media.id);
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        attachStream(media.id);
        return;
      }
      setStatus("failed");
      setError(err instanceof ApiError ? err.message : "提交转写失败");
    }
  }

  if (!media) return null;

  const running = status === "queued" || status === "running" || status === "loading";

  async function handleCopy() {
    if (!transcript) return;
    await navigator.clipboard.writeText(transcript);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  function handleExportTxt() {
    if (!media || !transcript) return;
    const blob = new Blob([transcript], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${media.filename.replace(/\.[^.]+$/, "")}-transcript.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`全文转写 — ${media.filename}`}
      className="fixed inset-0 z-40 flex justify-end bg-black/65 backdrop-blur-xs"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="flex h-full w-full max-w-2xl flex-col border-l border-border bg-surface shadow-2xl">
        <header className="flex items-center justify-between gap-3 border-b border-border px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-accent-secondary" />
              <span className="font-mono text-xs font-medium text-accent-secondary uppercase">
                Full ASR Transcript
              </span>
            </div>
            <h2 className="mt-0.5 truncate text-base font-semibold text-text">{media.filename}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭逐字稿抽屉"
            className="rounded-lg p-2 text-text-muted transition hover:bg-surface-2 hover:text-text"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-bg px-3.5 py-2.5 text-xs">
            <span className="font-mono text-text-muted">
              {transcript ? `共 ${transcript.length} 字` : "尚未提取全文语音"}
            </span>
            <div className="flex items-center gap-1.5">
              {!demoMode && (
                <button
                  type="button"
                  disabled={running}
                  onClick={() => void handleStartTranscribe()}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-accent hover:text-accent disabled:opacity-50"
                >
                  {running ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <RefreshCw className="h-3.5 w-3.5" />
                  )}
                  {transcript ? "重新转写" : "开始全文转写"}
                </button>
              )}
              <button
                type="button"
                disabled={!transcript}
                onClick={() => void handleCopy()}
                className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-border-input hover:text-text disabled:opacity-40"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "已复制" : "复制"}
              </button>
              <button
                type="button"
                disabled={!transcript}
                onClick={handleExportTxt}
                className="inline-flex items-center gap-1 rounded-lg bg-accent px-2.5 py-1.5 text-xs font-semibold text-on-accent transition hover:brightness-110 disabled:opacity-40"
              >
                <Download className="h-3.5 w-3.5" />
                导出 .txt
              </button>
            </div>
          </div>

          {running && (
            <div className="flex items-center gap-2.5 rounded-xl border border-accent-secondary/40 bg-accent-secondary/10 px-4 py-3 text-xs text-accent-secondary">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>{message || "正在提取全文语音…"}</span>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-danger/40 bg-danger/10 px-4 py-3 text-xs text-danger"
            >
              {error}
            </div>
          )}

          {transcript ? (
            <pre className="whitespace-pre-wrap rounded-2xl border border-border bg-bg p-5 font-sans text-sm leading-7 text-text/95">
              {transcript}
            </pre>
          ) : !running ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-border bg-bg py-16 text-center">
              <FileText className="mb-3 h-8 w-8 text-text-muted/60" />
              <p className="text-sm text-text">点击右上角「开始全文转写」提取完整语音逐字稿</p>
              <p className="mt-1 text-xs text-text-muted">
                如果该视频已跑过 Video Agent，将直接秒级复用已有语音切片
              </p>
            </div>
          ) : null}
        </div>
      </aside>
    </div>
  );
}
