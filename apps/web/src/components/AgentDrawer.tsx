"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  Copy,
  Download,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";

import { ApiError, api } from "@/lib/api";
import {
  GOAL_PRESETS,
  MODE_OPTIONS,
  TERMINAL_JOB_STATUSES,
  type AnalysisMode,
  type MediaOut,
  type TaskEventPayload,
} from "@/lib/types";
import { SafeMarkdown } from "./SafeMarkdown";

export interface ActiveTaskState {
  mediaId: string;
  goal: string;
  mode: AnalysisMode;
  status: string;
  stage: string;
  message: string;
  reconnectingAttempt: number;
  resultMarkdown: string | null;
  evaluation: TaskEventPayload["evaluation"];
  trace: TaskEventPayload["trace"];
  errorMessage: string | null;
  startedAt: number;
}

interface AgentDrawerProps {
  media: MediaOut | null;
  activeTask: ActiveTaskState | null;
  onClose: () => void;
  onStartTask: (media: MediaOut, goal: string, mode: AnalysisMode) => Promise<void>;
  onResetTaskView: (mediaId: string) => void;
}

const STAGE_LABELS: Record<string, string> = {
  VIDEO_CONTEXT: "多模态解析",
  EXECUTOR: "Agent 推理",
  CRITIC: "确定性核验",
};

export function AgentDrawer({
  media,
  activeTask,
  onClose,
  onStartTask,
  onResetTaskView,
}: AgentDrawerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pendingSeekAbort = useRef<AbortController | null>(null);

  const [playbackUrl, setPlaybackUrl] = useState<string | null>(null);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const [mode, setMode] = useState<AnalysisMode>("GENERAL");
  const [goal, setGoal] = useState(GOAL_PRESETS[0].goal);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);

  // Load signed playback URL + restore saved draft when media changes
  useEffect(() => {
    if (!media) {
      setPlaybackUrl(null);
      setPlaybackError(null);
      return;
    }

    let cancelled = false;
    setPlaybackUrl(null);
    setPlaybackError(null);
    setFormError(null);

    const savedGoal = window.localStorage.getItem(`frameproof:goal:${media.id}`);
    const savedMode = window.localStorage.getItem(`frameproof:mode:${media.id}`) as AnalysisMode | null;
    if (savedGoal) setGoal(savedGoal);
    if (savedMode && MODE_OPTIONS.some((m) => m.value === savedMode)) setMode(savedMode);

    api
      .getPlaybackUrl(media.id)
      .then((res) => {
        if (!cancelled) setPlaybackUrl(res.url);
      })
      .catch((err) => {
        if (!cancelled) {
          setPlaybackError(err instanceof ApiError ? err.message : "加载视频播放地址失败");
        }
      });

    return () => {
      cancelled = true;
      pendingSeekAbort.current?.abort();
    };
  }, [media]);

  // Persist draft edits per media
  useEffect(() => {
    if (!media) return;
    window.localStorage.setItem(`frameproof:goal:${media.id}`, goal);
    window.localStorage.setItem(`frameproof:mode:${media.id}`, mode);
  }, [media, goal, mode]);

  // Live elapsed timer while task is running
  const isRunning = Boolean(activeTask && !TERMINAL_JOB_STATUSES.has(activeTask.status));
  useEffect(() => {
    if (!isRunning || !activeTask) {
      setElapsedSec(0);
      return;
    }
    const tick = () => setElapsedSec(Math.max(0, Math.floor((Date.now() - activeTask.startedAt) / 1000)));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [isRunning, activeTask]);

  // Escape closes drawer without killing background SSE stream
  useEffect(() => {
    if (!media) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [media, onClose]);

  const seekVideo = useCallback((seconds: number) => {
    const player = videoRef.current;
    if (!player) return;

    pendingSeekAbort.current?.abort();
    const applySeek = () => {
      const maxT =
        Number.isFinite(player.duration) && player.duration > 0.2
          ? player.duration - 0.1
          : seconds;
      player.currentTime = Math.max(0, Math.min(seconds, maxT));
      void player.play().catch(() => {});
      player.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };

    if (player.readyState === 0) {
      const ac = new AbortController();
      pendingSeekAbort.current = ac;
      player.addEventListener("loadedmetadata", applySeek, { once: true, signal: ac.signal });
      player.load();
    } else {
      applySeek();
    }
  }, []);

  if (!media) return null;

  async function handleStart(e?: React.FormEvent) {
    e?.preventDefault();
    if (!media || submitting) return;
    const trimmed = goal.trim();
    if (!trimmed) {
      setFormError("请输入分析目标。");
      return;
    }
    setFormError(null);
    setSubmitting(true);
    try {
      await onStartTask(media, trimmed, mode);
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : "提交分析失败");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCopy() {
    if (!activeTask?.resultMarkdown) return;
    await navigator.clipboard.writeText(activeTask.resultMarkdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  function handleExportMarkdown() {
    if (!media || !activeTask?.resultMarkdown) return;
    const blob = new Blob([activeTask.resultMarkdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${media.filename.replace(/\.[^.]+$/, "")}-frameproof.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const mm = String(Math.floor(elapsedSec / 60)).padStart(2, "0");
  const ss = String(elapsedSec % 60).padStart(2, "0");

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Video Agent — ${media.filename}`}
      className="fixed inset-0 z-40 flex justify-end bg-black/65 backdrop-blur-xs"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="flex h-full w-full max-w-3xl flex-col border-l border-border bg-surface shadow-2xl">
        {/* Drawer Header */}
        <header className="flex items-center justify-between gap-3 border-b border-border px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-accent" />
              <span className="font-mono text-xs font-medium tracking-wide text-accent uppercase">
                Video Agent Workbench
              </span>
            </div>
            <h2 className="mt-0.5 truncate text-base font-semibold text-text">{media.filename}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭抽屉"
            className="rounded-lg p-2 text-text-muted transition hover:bg-surface-2 hover:text-text"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          {/* Embedded Video Player */}
          <div className="overflow-hidden rounded-xl border border-border bg-bg">
            {playbackUrl ? (
              <video
                ref={videoRef}
                src={playbackUrl}
                controls
                preload="metadata"
                className="max-h-72 w-full bg-black"
              />
            ) : playbackError ? (
              <div className="flex h-44 flex-col items-center justify-center gap-2 p-4 text-xs text-danger">
                <p>{playbackError}</p>
              </div>
            ) : (
              <div className="flex h-44 items-center justify-center gap-2 text-xs text-text-muted">
                <Loader2 className="h-4 w-4 animate-spin text-accent" />
                正在加载签名视频流…
              </div>
            )}
          </div>

          {/* State 1: Running SSE Progress */}
          {isRunning && activeTask && (
            <section className="space-y-4 rounded-2xl border border-accent/30 bg-bg p-5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <Loader2 className="h-5 w-5 animate-spin text-accent" />
                  <div>
                    <p className="text-sm font-semibold text-text">{activeTask.message}</p>
                    <p className="mt-0.5 font-mono text-xs text-text-muted">
                      阶段：{activeTask.stage} · 已等待 {mm}:{ss}
                    </p>
                  </div>
                </div>
                <span className="rounded-full bg-accent/15 px-3 py-1 font-mono text-xs text-accent">
                  SSE LIVE
                </span>
              </div>

              {activeTask.reconnectingAttempt > 0 && (
                <div className="rounded-xl border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
                  连接中断，正在自动指数退避重连（第 {activeTask.reconnectingAttempt} 次）…
                </div>
              )}

              <p className="text-xs text-text-muted">
                提示：关闭抽屉不会中断后台分析，你可以在顶部状态栏随时切回查看结果。
              </p>
            </section>
          )}

          {/* State 2: Completed Result + Diagnostics */}
          {activeTask && activeTask.resultMarkdown && !isRunning && (
            <section className="space-y-4">
              {/* Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-bg px-3.5 py-2.5">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  {activeTask.evaluation?.passed ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-success/15 px-2.5 py-1 font-medium text-success">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      证据核验通过
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded-full bg-warning/15 px-2.5 py-1 font-medium text-warning">
                      <ShieldAlert className="h-3.5 w-3.5" />
                      含待核验引文
                    </span>
                  )}

                  {activeTask.evaluation && (
                    <span className="rounded-full bg-surface-2 px-2.5 py-1 font-mono text-text-muted">
                      引文匹配 {Math.round(activeTask.evaluation.citation_match_rate * 100)}%
                    </span>
                  )}

                  {activeTask.trace?.stage_duration_ms &&
                    Object.entries(activeTask.trace.stage_duration_ms).map(([k, ms]) => (
                      <span
                        key={k}
                        className="rounded-full bg-surface-2 px-2.5 py-1 font-mono text-text-muted"
                      >
                        {STAGE_LABELS[k] || k} {(ms / 1000).toFixed(1)}s
                      </span>
                    ))}
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onResetTaskView(media.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-border-input hover:text-text"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    换目标重跑
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleCopy()}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-border-input hover:text-text"
                  >
                    {copied ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
                    {copied ? "已复制" : "复制"}
                  </button>
                  <button
                    type="button"
                    onClick={handleExportMarkdown}
                    className="inline-flex items-center gap-1 rounded-lg bg-accent px-2.5 py-1.5 text-xs font-semibold text-on-accent transition hover:brightness-110"
                  >
                    <Download className="h-3.5 w-3.5" />
                    导出 .md
                  </button>
                </div>
              </div>

              {/* Safe Markdown Result with Clickable Timestamps */}
              <div className="rounded-2xl border border-border bg-bg p-5">
                <SafeMarkdown markdown={activeTask.resultMarkdown} onSeek={seekVideo} />
              </div>
            </section>
          )}

          {/* State 3: Goal Composer (shown when no result or failed) */}
          {(!activeTask || (!isRunning && !activeTask.resultMarkdown)) && (
            <form onSubmit={handleStart} className="space-y-4 rounded-2xl border border-border bg-bg p-5">
              {activeTask?.errorMessage && (
                <div
                  role="alert"
                  className="rounded-xl border border-danger/40 bg-danger/10 px-3.5 py-2.5 text-xs text-danger"
                >
                  上次分析失败：{activeTask.errorMessage}
                </div>
              )}

              <div>
                <span className="mb-2 block text-xs font-medium text-text-muted">分析模式</span>
                <div className="grid grid-cols-2 gap-2">
                  {MODE_OPTIONS.map((opt) => {
                    const active = mode === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setMode(opt.value)}
                        className={`rounded-xl border p-3 text-left transition ${
                          active
                            ? "border-accent bg-accent/10"
                            : "border-border bg-surface hover:border-border-input"
                        }`}
                      >
                        <div className={`text-sm font-semibold ${active ? "text-accent" : "text-text"}`}>
                          {opt.label}
                        </div>
                        <div className="mt-0.5 text-xs text-text-muted">{opt.hint}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between">
                  <label htmlFor="agent-goal-input" className="text-xs font-medium text-text-muted">
                    分析目标（支持 Ctrl/⌘ + Enter 提交）
                  </label>
                  <div className="flex gap-1.5">
                    {GOAL_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() => {
                          setMode(preset.mode);
                          setGoal(preset.goal);
                        }}
                        className="rounded-md border border-border bg-surface px-2 py-0.5 text-xs text-text-muted transition hover:border-accent hover:text-accent"
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>
                <textarea
                  id="agent-goal-input"
                  rows={4}
                  maxLength={500}
                  value={goal}
                  onChange={(e) => setGoal(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      void handleStart();
                    }
                  }}
                  placeholder="告诉 Video Agent 你希望从这段视频里提炼什么…"
                  className="w-full rounded-xl border border-border-input bg-surface p-3 text-sm text-text placeholder:text-text-muted/60 focus:border-accent"
                />
                <div className="mt-1 flex justify-end font-mono text-xs text-text-muted">
                  {goal.length} / 500
                </div>
              </div>

              {formError && (
                <div
                  role="alert"
                  className="rounded-xl border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger"
                >
                  {formError}
                </div>
              )}

              <button
                type="submit"
                disabled={submitting || !goal.trim()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-accent px-4 py-3 text-sm font-semibold text-on-accent transition hover:brightness-110 disabled:opacity-60"
              >
                {submitting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                开始证据约束分析
              </button>
            </form>
          )}
        </div>
      </aside>
    </div>
  );
}
