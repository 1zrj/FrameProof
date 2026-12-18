"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Edit3,
  Loader2,
  MessageSquare,
  Play,
  Plus,
  RefreshCw,
  Search,
  Send,
  ShieldAlert,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from "lucide-react";

import { ApiError, api } from "@/lib/api";
import { followUpSources } from "@/lib/followUpSources";
import { preferredJob } from "@/lib/recovery";
import {
  DEMO_EVIDENCE_DETAILS,
  DEMO_EVIDENCE_HITS,
  DEMO_FOLLOWUPS,
} from "@/lib/demoData";
import {
  GOAL_PRESETS,
  MODE_OPTIONS,
  TERMINAL_JOB_STATUSES,
  type AgentPlan,
  type AnalysisJobOut,
  type AnalysisMode,
  type AnalysisTrace,
  type EvidenceDetailOut,
  type EvidenceHitOut,
  type FollowUpMessageOut,
  type JobSummary,
  type MediaOut,
  type ModeSelection,
  type TaskEventPayload,
} from "@/lib/types";
import { SafeMarkdown } from "./SafeMarkdown";

export interface ActiveTaskState {
  jobId?: string;
  mediaId: string;
  goal: string;
  mode: AnalysisMode;
  routeReason?: string;
  status: string;
  stage: string;
  message: string;
  reconnectingAttempt: number;
  plan: AgentPlan | null;
  resultMarkdown: string | null;
  evaluation: TaskEventPayload["evaluation"];
  trace: TaskEventPayload["trace"];
  errorMessage: string | null;
  startedAt: number;
}

interface AgentDrawerProps {
  media: MediaOut | null;
  activeTask: ActiveTaskState | null;
  demoMode?: boolean;
  onClose: () => void;
  onRestore: (job: AnalysisJobOut) => void;
  onStartTask: (
    media: MediaOut,
    goal: string,
    mode: AnalysisMode,
    routeReason?: string,
  ) => Promise<void>;
  onRevisePlan: (
    media: MediaOut,
    goal: string,
    mode: AnalysisMode,
    tasks: string[],
    comment: string,
  ) => Promise<void>;
  onResetTaskView: (mediaId: string) => void;
}

const STAGE_LABELS: Record<string, string> = {
  VIDEO_INDEX: "分层索引",
  VIDEO_CONTEXT: "多模态解析",
  RETRIEVAL: "混合检索",
  PLANNER: "规划",
  EXECUTOR: "推理",
  CRITIC: "核验",
};

function formatMs(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function ChapterNavigation({ index, onSeek }: {
  index?: AnalysisTrace["video_index"];
  onSeek: (seconds: number) => void;
}) {
  if (!index?.chapters.length) return null;
  return (
    <details className="rounded-xl border border-border bg-bg px-4 py-3 text-xs">
      <summary className="cursor-pointer font-medium text-text">
        章节导航 · {index.chapters.length} 节
        <span className="ml-2 text-text-muted">{index.level} · {index.window_count} 个分块</span>
      </summary>
      <p className="mt-3 text-text-muted">
        {index.degraded ? "部分摘要生成失败，已保留分段导航。" : "摘要仅供定位，点击章节回到视频核对。"}
      </p>
      {index.overview && <p className="mt-2 leading-relaxed text-text">{index.overview}</p>}
      <ol className="mt-2 max-h-56 space-y-1 overflow-y-auto">
        {index.chapters.map((chapter) => (
          <li key={chapter.start_ms}>
            <button
              type="button"
              className="flex w-full items-baseline gap-3 rounded-lg px-2 py-2 text-left hover:bg-surface-2"
              onClick={() => onSeek(chapter.start_ms / 1000)}
            >
              <span className="shrink-0 font-mono text-accent">{formatMs(chapter.start_ms)}</span>
              <span className="break-words text-text">{chapter.title}</span>
            </button>
          </li>
        ))}
      </ol>
    </details>
  );
}

export function AgentDrawer({
  media,
  activeTask,
  demoMode = false,
  onClose,
  onRestore,
  onStartTask,
  onRevisePlan,
  onResetTaskView,
}: AgentDrawerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pendingSeekAbort = useRef<AbortController | null>(null);
  const evidenceReqVer = useRef(0);

  const [playbackUrl, setPlaybackUrl] = useState<string | null>(null);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const [modeSelection, setModeSelection] = useState<ModeSelection>("AUTO");
  const [goal, setGoal] = useState(GOAL_PRESETS[0].goal);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);

  // Plan editor state
  const [planOpen, setPlanOpen] = useState(false);
  const [editingPlan, setEditingPlan] = useState(false);
  const [draftTasks, setDraftTasks] = useState<string[]>([]);
  const [reviseComment, setReviseComment] = useState("");
  const [revising, setRevising] = useState(false);

  // Evidence search & lazy detail state
  const [evidenceQuery, setEvidenceQuery] = useState("");
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceHits, setEvidenceHits] = useState<EvidenceHitOut[] | null>(null);
  const [expandedDetail, setExpandedDetail] = useState<Record<number, EvidenceDetailOut>>({});
  const [loadingDetailMs, setLoadingDetailMs] = useState<number | null>(null);

  // Follow-up Q&A & Feedback state
  const [followUps, setFollowUps] = useState<FollowUpMessageOut[]>([]);
  const [followUpInput, setFollowUpInput] = useState("");
  const [followUpLoading, setFollowUpLoading] = useState(false);
  const [followUpError, setFollowUpError] = useState<string | null>(null);
  const [feedbackRating, setFeedbackRating] = useState<-1 | 1 | null>(null);
  const [history, setHistory] = useState<JobSummary[]>([]);
  const [historyError, setHistoryError] = useState(false);
  const [restoring, setRestoring] = useState(Boolean(media && !demoMode && !activeTask));
  const [archiveId, setArchiveId] = useState("");
  const [archive, setArchive] = useState<AnalysisJobOut | null>(null);
  const [archiveError, setArchiveError] = useState(false);
  const mediaId = media?.id;
  const currentId = activeTask?.jobId;
  const currentStatus = activeTask?.status;

  useEffect(() => {
    if (!mediaId || demoMode) return;
    let cancelled = false;
    async function loadHistory(id: string) {
      const rows = await api.analysisHistory(id);
      if (cancelled) return;
      setHistoryError(false);
      setHistory(rows.filter((row) =>
        row.status === "completed" || row.status === "completed_with_warnings"
      ));
      const recent = preferredJob(rows);
      if (!currentId && recent) {
        const job = await api.getAnalysisJob(recent.id);
        if (!cancelled) onRestore(job);
      }
    }
    loadHistory(mediaId)
      .catch(() => { if (!cancelled) setHistoryError(true); })
      .finally(() => { if (!cancelled) setRestoring(false); });
    return () => { cancelled = true; };
  }, [mediaId, demoMode, currentId, currentStatus, onRestore]);

  useEffect(() => {
    if (!archiveId) return;
    let cancelled = false;
    api.getAnalysisJob(archiveId)
      .then((job) => { if (!cancelled) setArchive(job); })
      .catch(() => { if (!cancelled) setArchiveError(true); });
    return () => { cancelled = true; };
  }, [archiveId]);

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
    setEditingPlan(false);
    setEvidenceQuery("");
    setEvidenceHits(null);
    setExpandedDetail({});
    setFollowUps([]);
    setFollowUpInput("");
    setFollowUpError(null);
    setFeedbackRating(null);

    const savedGoal = window.localStorage.getItem(`frameproof:goal:${media.id}`);
    const savedMode = window.localStorage.getItem(
      `frameproof:mode:${media.id}`,
    ) as ModeSelection | null;
    if (savedGoal) setGoal(savedGoal);
    if (savedMode && MODE_OPTIONS.some((m) => m.value === savedMode)) setModeSelection(savedMode);

    if (demoMode) {
      setPlaybackUrl(null);
      setPlaybackError("离线 Demo 模式（无真实视频流，点击 [mm:ss] 仍可体验交互反馈）");
      return;
    }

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

  // Load existing follow-up history when result is ready
  useEffect(() => {
    if (!media || !activeTask?.resultMarkdown) return;
    if (demoMode) {
      setFollowUps(DEMO_FOLLOWUPS);
      return;
    }
    let cancelled = false;
    api
      .listFollowUps(media.id, activeTask.goal, activeTask.mode)
      .then((rows) => {
        if (!cancelled) setFollowUps(rows);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [media, demoMode, activeTask?.goal, activeTask?.mode, activeTask?.resultMarkdown]);

  // Persist draft edits per media
  useEffect(() => {
    if (!media) return;
    window.localStorage.setItem(`frameproof:goal:${media.id}`, goal);
    window.localStorage.setItem(`frameproof:mode:${media.id}`, modeSelection);
  }, [media, goal, modeSelection]);

  const isRunning = Boolean(activeTask && !TERMINAL_JOB_STATUSES.has(activeTask.status));
  useEffect(() => {
    if (!isRunning || !activeTask) {
      setElapsedSec(0);
      return;
    }
    const tick = () =>
      setElapsedSec(Math.max(0, Math.floor((Date.now() - activeTask.startedAt) / 1000)));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [isRunning, activeTask]);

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
      let resolvedMode: AnalysisMode;
      let routeReason: string | undefined;
      if (modeSelection === "AUTO") {
        try {
          const routed = await api.routeMode(trimmed);
          resolvedMode = routed.mode;
          routeReason = routed.reason;
        } catch {
          resolvedMode = "GENERAL";
          routeReason = "自动路由不可用，回退通用模式";
        }
      } else {
        resolvedMode = modeSelection;
      }
      await onStartTask(media, trimmed, resolvedMode, routeReason);
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : "提交分析失败");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSubmitRevision() {
    if (!media || !activeTask || revising) return;
    const cleaned = draftTasks.map((t) => t.trim()).filter(Boolean).slice(0, 5);
    if (cleaned.length === 0) return;
    setRevising(true);
    try {
      await onRevisePlan(media, activeTask.goal, activeTask.mode, cleaned, reviseComment.trim());
      setEditingPlan(false);
      setReviseComment("");
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : "提交修订计划失败");
    } finally {
      setRevising(false);
    }
  }

  async function handleSearchEvidence(e: React.FormEvent) {
    e.preventDefault();
    if (!media || !evidenceQuery.trim()) return;
    if (demoMode) {
      const q = evidenceQuery.trim().toLowerCase();
      setEvidenceHits(
        DEMO_EVIDENCE_HITS.filter((h) => h.snippet.toLowerCase().includes(q) || q.length <= 2),
      );
      return;
    }
    const ver = ++evidenceReqVer.current;
    setEvidenceLoading(true);
    try {
      const hits = await api.searchEvidence(media.id, evidenceQuery.trim(), 8);
      if (ver === evidenceReqVer.current) setEvidenceHits(hits);
    } catch {
      if (ver === evidenceReqVer.current) setEvidenceHits([]);
    } finally {
      if (ver === evidenceReqVer.current) setEvidenceLoading(false);
    }
  }

  async function handleFocusEvidence(hit: EvidenceHitOut) {
    if (!media) return;
    seekVideo(Math.floor(hit.start_ms / 1000));
    if (expandedDetail[hit.start_ms]) return;
    if (demoMode) {
      const demoDetail = DEMO_EVIDENCE_DETAILS[hit.start_ms];
      if (demoDetail) setExpandedDetail((prev) => ({ ...prev, [hit.start_ms]: demoDetail }));
      return;
    }
    setLoadingDetailMs(hit.start_ms);
    try {
      const detail = await api.getEvidenceDetail(media.id, hit.start_ms);
      setExpandedDetail((prev) => ({ ...prev, [hit.start_ms]: detail }));
    } catch {
      // keep card clickable even if detail fetch fails
    } finally {
      setLoadingDetailMs((cur) => (cur === hit.start_ms ? null : cur));
    }
  }

  async function handleAskFollowUp(e?: React.FormEvent) {
    e?.preventDefault();
    if (!media || !activeTask || followUpLoading) return;
    const q = followUpInput.trim();
    if (!q) return;
    if (demoMode) {
      setFollowUps((prev) => [
        ...prev,
        {
          id: `demo-${Date.now()}`,
          question: q,
          answer: `（Demo 模拟回答）已调用 \`searchEvidence\` 检索到相关片段 [01:12] 与 [06:18]，可点击时间戳核验原文。`,
          citations_json: [{ start_ms: 72_000, source: "ASR" }, { start_ms: 378_000, source: "OCR" }],
          created_at: new Date().toISOString(),
        },
      ]);
      setFollowUpInput("");
      return;
    }
    setFollowUpError(null);
    setFollowUpLoading(true);
    try {
      const msg = await api.askFollowUp(media.id, q, activeTask.goal, activeTask.mode);
      setFollowUps((prev) => [...prev, msg]);
      setFollowUpInput("");
    } catch (err) {
      setFollowUpError(err instanceof ApiError ? err.message : "追问失败，请稍后重试");
    } finally {
      setFollowUpLoading(false);
    }
  }

  async function handleFeedback(rating: -1 | 1) {
    if (!media || !activeTask) return;
    setFeedbackRating(rating);
    if (demoMode) return;
    await api.submitFeedback(media.id, activeTask.goal, activeTask.mode, rating).catch(() => {});
  }

  function buildFullExportMarkdown(): string {
    if (!activeTask?.resultMarkdown) return "";
    if (followUps.length === 0) return activeTask.resultMarkdown;
    const extras = followUps
      .map((item) => `\n\n## 追问：${item.question}\n\n${item.answer}`)
      .join("");
    return `${activeTask.resultMarkdown}${extras}`;
  }

  async function handleCopy() {
    const full = buildFullExportMarkdown();
    if (!full) return;
    await navigator.clipboard.writeText(full);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  function handleExportMarkdown() {
    const full = buildFullExportMarkdown();
    if (!media || !full) return;
    const blob = new Blob([full], { type: "text/markdown;charset=utf-8" });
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
              {activeTask?.routeReason && (
                <span className="rounded-full bg-surface-2 px-2 py-0.5 text-[11px] text-text-muted">
                  AUTO → {activeTask.mode}
                </span>
              )}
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

          {historyError && (
            <p role="alert" className="text-xs text-warning">分析历史加载失败，请重新打开视频。</p>
          )}
          {history.length > 0 && (
            <section className="space-y-3 rounded-xl border border-border bg-bg p-3">
              <label className="flex items-center gap-3 text-xs text-text-muted">
                <span className="shrink-0">历史报告</span>
                <select
                  className="min-w-0 flex-1 truncate rounded-lg border border-border bg-surface p-2 text-text"
                  value={archiveId}
                  onChange={(e) => {
                    setArchive(null);
                    setArchiveError(false);
                    setArchiveId(e.target.value);
                  }}
                >
                  <option value="">查看当前任务</option>
                  {history.map((item) => (
                    <option key={item.id} value={item.id}>
                      {new Date(item.created_at).toLocaleString("zh-CN")} · {item.job_type === "REVISE" ? "修订" : "分析"} · {item.goal}
                    </option>
                  ))}
                </select>
              </label>
              {archiveId && (
                <>
                  <div className="flex items-center justify-between text-xs text-text-muted">
                    <span>历史版本 · 只读</span>
                    <button type="button" className="text-accent" onClick={() => setArchiveId("")}>
                      返回当前任务
                    </button>
                  </div>
                  <ChapterNavigation index={archive?.trace_json?.video_index} onSeek={seekVideo} />
                  {archiveError ? <p role="alert">无法加载报告，请重新选择。</p>
                    : archive?.result_json?.markdown
                      ? <SafeMarkdown markdown={archive.result_json.markdown} onSeek={seekVideo} />
                      : <p role="status">正在加载报告…</p>}
                </>
              )}
            </section>
          )}
          {restoring && !activeTask && <p role="status">正在恢复分析记录…</p>}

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

              {activeTask.plan?.tasks?.length ? (
                <div className="rounded-xl border border-border bg-surface p-3 text-xs">
                  <div className="mb-1.5 font-medium text-text-muted">Planner 执行计划</div>
                  <ol className="list-decimal space-y-1 pl-4 text-text/90">
                    {activeTask.plan.tasks.map((task, idx) => (
                      <li key={idx}>{task}</li>
                    ))}
                  </ol>
                </div>
              ) : null}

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

          {/* State 2: Completed Result + Diagnostics + Plan Editor + Evidence Search + Follow-Up */}
          {!archiveId && activeTask && activeTask.resultMarkdown && !isRunning && (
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

                  {activeTask.trace?.rounds && (
                    <span className="rounded-full bg-surface-2 px-2.5 py-1 font-mono text-text-muted">
                      {activeTask.trace.rounds} 轮校验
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
                    onClick={() => void handleFeedback(1)}
                    aria-label="赞"
                    className={`rounded-lg border p-1.5 transition ${
                      feedbackRating === 1
                        ? "border-success bg-success/15 text-success"
                        : "border-border text-text-muted hover:text-text"
                    }`}
                  >
                    <ThumbsUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleFeedback(-1)}
                    aria-label="踩"
                    className={`rounded-lg border p-1.5 transition ${
                      feedbackRating === -1
                        ? "border-danger bg-danger/15 text-danger"
                        : "border-border text-text-muted hover:text-text"
                    }`}
                  >
                    <ThumbsDown className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onResetTaskView(media.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-border-input hover:text-text"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    换目标
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleCopy()}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs text-text-muted transition hover:border-border-input hover:text-text"
                  >
                    {copied ? (
                      <Check className="h-3.5 w-3.5 text-success" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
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

              <ChapterNavigation index={activeTask.trace?.video_index} onSeek={seekVideo} />
              {/* Collapsible Planner Inspector & Interactive Plan Editor */}
              {activeTask.plan?.tasks?.length ? (
                <div className="rounded-xl border border-border bg-bg">
                  <button
                    type="button"
                    onClick={() => setPlanOpen((v) => !v)}
                    className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-medium text-text-muted hover:text-text"
                  >
                    <span>分析计划（{activeTask.plan.tasks.length} 步）</span>
                    {planOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>

                  {planOpen && (
                    <div className="space-y-3 border-t border-border p-4 text-xs">
                      {!editingPlan ? (
                        <>
                          <ol className="list-decimal space-y-1.5 pl-4 text-text/90">
                            {activeTask.plan.tasks.map((t, idx) => (
                              <li key={idx}>{t}</li>
                            ))}
                          </ol>
                          <button
                            type="button"
                            onClick={() => {
                              setDraftTasks([...(activeTask.plan?.tasks ?? [])]);
                              setEditingPlan(true);
                            }}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-border px-3 py-1.5 text-xs text-accent transition hover:border-accent"
                          >
                            <Edit3 className="h-3.5 w-3.5" />
                            调整计划并重跑
                          </button>
                        </>
                      ) : (
                        <div className="space-y-2.5">
                          {draftTasks.map((t, idx) => (
                            <div key={idx} className="flex items-center gap-2">
                              <input
                                type="text"
                                value={t}
                                maxLength={200}
                                onChange={(e) => {
                                  const next = [...draftTasks];
                                  next[idx] = e.target.value;
                                  setDraftTasks(next);
                                }}
                                className="flex-1 rounded-lg border border-border-input bg-surface px-2.5 py-1.5 text-xs text-text"
                              />
                              {draftTasks.length > 1 && (
                                <button
                                  type="button"
                                  aria-label="删除步骤"
                                  onClick={() =>
                                    setDraftTasks(draftTasks.filter((_, i) => i !== idx))
                                  }
                                  className="rounded-lg p-1.5 text-text-muted hover:text-danger"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              )}
                            </div>
                          ))}
                          {draftTasks.length < 5 && (
                            <button
                              type="button"
                              onClick={() => setDraftTasks([...draftTasks, ""])}
                              className="inline-flex items-center gap-1 text-xs text-accent hover:underline"
                            >
                              <Plus className="h-3.5 w-3.5" />
                              新增步骤（最多 5 条）
                            </button>
                          )}
                          <input
                            type="text"
                            value={reviseComment}
                            onChange={(e) => setReviseComment(e.target.value)}
                            placeholder="补充说明（可选，例如：重点展开代码实现）"
                            className="w-full rounded-lg border border-border bg-surface px-2.5 py-1.5 text-xs text-text"
                          />
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              disabled={revising}
                              onClick={() => void handleSubmitRevision()}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-semibold text-on-accent disabled:opacity-60"
                            >
                              {revising && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                              提交修订重跑
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingPlan(false)}
                              className="rounded-lg border border-border px-3 py-1.5 text-xs text-text-muted"
                            >
                              取消
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ) : null}

              {/* Safe Markdown Result with Clickable Timestamps */}
              <div className="rounded-2xl border border-border bg-bg p-5">
                <SafeMarkdown markdown={activeTask.resultMarkdown} onSeek={seekVideo} />
              </div>

              {/* Interactive Evidence Search Cards + Lazy Detail Expansion */}
              <div className="space-y-3 rounded-2xl border border-border bg-bg p-4">
                <form onSubmit={handleSearchEvidence} className="flex items-center gap-2">
                  <div className="relative flex-1">
                    <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-text-muted" />
                    <input
                      type="search"
                      value={evidenceQuery}
                      onChange={(e) => {
                        evidenceReqVer.current += 1;
                        setEvidenceQuery(e.target.value);
                      }}
                      placeholder="在当前视频中混合检索原始语音 / 画面证据…"
                      className="w-full rounded-xl border border-border-input bg-surface py-2 pr-3 pl-8 text-xs text-text placeholder:text-text-muted/60 focus:border-accent"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={evidenceLoading || !evidenceQuery.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-accent/40 bg-accent/10 px-3.5 py-2 text-xs font-medium text-accent transition hover:bg-accent hover:text-on-accent disabled:opacity-50"
                  >
                    {evidenceLoading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Search className="h-3.5 w-3.5" />
                    )}
                    检索证据
                  </button>
                </form>

                {evidenceHits !== null && (
                  <div className="space-y-2">
                    {evidenceHits.length === 0 ? (
                      <p className="text-xs text-text-muted">未找到匹配的原始证据片段。</p>
                    ) : (
                      evidenceHits.map((hit) => {
                        const detail = expandedDetail[hit.start_ms];
                        return (
                          <div
                            key={hit.start_ms}
                            className="rounded-xl border border-border bg-surface p-3 transition hover:border-border-input"
                          >
                            <button
                              type="button"
                              onClick={() => void handleFocusEvidence(hit)}
                              className="flex w-full items-start justify-between gap-2 text-left"
                            >
                              <div className="space-y-1">
                                <div className="flex items-center gap-2">
                                  <span className="inline-flex items-center gap-1 rounded bg-accent-secondary/15 px-1.5 py-0.5 font-mono text-[11px] font-medium text-accent-secondary">
                                    <Play className="h-2.5 w-2.5 fill-current" />
                                    {formatMs(hit.start_ms)}
                                  </span>
                                  <span className="rounded bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] text-text-muted">
                                    {hit.source}
                                  </span>
                                </div>
                                <p className="text-xs leading-relaxed text-text/90">{hit.snippet}</p>
                              </div>
                              {loadingDetailMs === hit.start_ms && (
                                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-accent" />
                              )}
                            </button>

                            {detail && (
                              <div className="mt-2.5 space-y-1.5 border-t border-border pt-2.5 text-xs text-text-muted">
                                {detail.transcript && (
                                  <p>
                                    <span className="font-mono text-text">ASR: </span>
                                    {detail.transcript}
                                  </p>
                                )}
                                {detail.ocr_texts.length > 0 && (
                                  <p>
                                    <span className="font-mono text-text">OCR: </span>
                                    {detail.ocr_texts.join(" | ")}
                                  </p>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </div>

              {/* Multi-Turn Follow-Up Q&A Section */}
              <div className="space-y-3 rounded-2xl border border-border bg-bg p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-text">
                  <MessageSquare className="h-4 w-4 text-accent" />
                  围绕当前视频继续追问
                </div>

                {followUps.length > 0 && (
                  <div className="space-y-3">
                    {followUps.map((msg) => (
                      <div
                        key={msg.id}
                        className="space-y-2 rounded-xl border border-border bg-surface p-3.5"
                      >
                        <p className="text-xs font-semibold text-accent">Q: {msg.question}</p>
                        <SafeMarkdown markdown={msg.answer} onSeek={seekVideo} />
                        {msg.citations_json.length > 0 && (
                          <div className="flex flex-wrap gap-1.5" aria-label="回答引用的证据">
                            {followUpSources(msg.citations_json).map(({ ms, label, snippet }) => (
                              <button
                                key={ms}
                                type="button"
                                onClick={() => seekVideo(ms / 1000)}
                                title={snippet || `跳转到 ${formatMs(ms)}`}
                                className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg px-2 py-1 text-xs text-text-muted transition hover:border-accent hover:text-accent"
                              >
                                <Play className="h-3 w-3" aria-hidden />
                                <span className="font-mono">{formatMs(ms)}</span>
                                {label}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {followUpError && (
                  <div
                    role="alert"
                    className="rounded-xl border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger"
                  >
                    {followUpError}
                  </div>
                )}

                <form onSubmit={handleAskFollowUp} className="flex items-end gap-2">
                  <textarea
                    rows={2}
                    maxLength={500}
                    value={followUpInput}
                    onChange={(e) => setFollowUpInput(e.target.value)}
                    onKeyDown={(e) => {
                      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                        void handleAskFollowUp();
                      }
                    }}
                    placeholder="试试追问“第二个方案有什么优势？”或“对比第 2 分钟和第 6 分钟的内容”（Ctrl/⌘ + Enter 发送）"
                    className="flex-1 rounded-xl border border-border-input bg-surface p-2.5 text-xs text-text placeholder:text-text-muted/60 focus:border-accent"
                  />
                  <button
                    type="submit"
                    disabled={followUpLoading || !followUpInput.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-accent px-4 py-2.5 text-xs font-semibold text-on-accent transition hover:brightness-110 disabled:opacity-50"
                  >
                    {followUpLoading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Send className="h-3.5 w-3.5" />
                    )}
                    追问
                  </button>
                </form>
              </div>
            </section>
          )}

          {/* State 3: Goal Composer */}
          {!archiveId && !restoring && (!activeTask || (!isRunning && !activeTask.resultMarkdown)) && (
            <form
              onSubmit={handleStart}
              className="space-y-4 rounded-2xl border border-border bg-bg p-5"
            >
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
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {MODE_OPTIONS.map((opt) => {
                    const active = modeSelection === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setModeSelection(opt.value)}
                        className={`rounded-xl border p-3 text-left transition ${
                          opt.value === "AUTO" ? "sm:col-span-2" : ""
                        } ${
                          active
                            ? "border-accent bg-accent/10"
                            : "border-border bg-surface hover:border-border-input"
                        }`}
                      >
                        <div
                          className={`text-sm font-semibold ${active ? "text-accent" : "text-text"}`}
                        >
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
                          setModeSelection(preset.mode);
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
